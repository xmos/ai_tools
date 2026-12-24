// Copyright 2023 XMOS LIMITED. This Software is subject to the terms of the
// XMOS Public License: Version 1

#include "Transforms/Options.h"

#include "Utils/Util.h"
#include "IR/XCoreOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_ops_layout_helper.h"

namespace mlir::xcore {

namespace {
// Optimize TFL Unary Float op.
struct OptimizeUnaryFloatOp
    : public PassWrapper<OptimizeUnaryFloatOp, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OptimizeUnaryFloatOp)

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<TFL::TensorFlowLiteDialect>();
  }
  StringRef getArgument() const final { return "xcore-optimize-unary-float-op"; }
  StringRef getDescription() const final { return "Optimize TFL unary float op."; }
  void runOnOperation() override;
};

void calculateOutputScaleAndZeroPoint(
  double foutput0, double foutput1, int64_t ioutput0, int64_t ioutput1,
  int64_t *outputZeroPoint, double *outputScale) {
  // Calculate the output scale and output zero point
  // zero point = (f0*n1-f1*n0)/(f0-f1)
  double f0 = foutput0;
  double f1 = foutput1;
  double n0 = static_cast<double>(ioutput0);
  double n1 = static_cast<double>(ioutput1);
  *outputZeroPoint = static_cast<int64_t>((f0*n1-f1*n0)/(f0-f1));
  // scale = f0 / (n0 - z)
  *outputScale = f0 / (n0 - static_cast<double>(*outputZeroPoint));
}

struct MoveDequantForwardOverUnaryOpPattern
    : public OpRewritePattern<TFL::DequantizeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TFL::DequantizeOp dequantOp,
                                PatternRewriter &rewriter) const override {
    Operation* userOp = nullptr;
    func::ReturnOp returnOp = nullptr;
    // Ensure the DequantizeOp has a single use, we can accept if other use is ReturnOp
    for (auto *user : dequantOp.getResult().getUsers()) {
      if (isa<TFL::AbsOp, TFL::NegOp, TFL::SumOp>(user)
        && userOp == nullptr)
        userOp = user;
      else if (isa<func::ReturnOp>(user) && returnOp == nullptr)
        returnOp = dyn_cast<func::ReturnOp>(user);
      else{
        return failure();
      }
    }

    if (userOp == nullptr) return failure();

    if (returnOp) {
      // Verify that returnOp belongs to the entry function
      auto funcOp = returnOp->getParentOfType<func::FuncOp>();
      auto module = funcOp->getParentOfType<ModuleOp>();
      if (!funcOp || !module) return failure();
    }

    // Get input scale and zero point
    RankedTensorType inputType =
        dequantOp.getInput().getType().dyn_cast<RankedTensorType>();
    auto inputQType =
        inputType.getElementType().dyn_cast<mlir::quant::UniformQuantizedType>();
    double inputScale = inputQType.getScale();
    int64_t inputZeroPoint = inputQType.getZeroPoint();

    // Get the dequantized input
    int64_t qMin = QuantizedType::getDefaultMinimumForInteger(/*isSigned=*/true, 8);
    int64_t qMax = QuantizedType::getDefaultMaximumForInteger(/*isSigned=*/true, 8);
    double fInputMin = static_cast<double>((qMin - inputZeroPoint) * inputScale);
    double fInputMax = static_cast<double>((qMax - inputZeroPoint) * inputScale);

    Value newUnaryOpResult;
    auto loc = userOp->getLoc();
    auto input = dequantOp.getInput();

    // Retrieve the original unary operation's output type
    auto originalUnaryOutputType =
        userOp->getResult(0).getType().dyn_cast<RankedTensorType>();
    if (!originalUnaryOutputType)
      return failure();

    if (auto absOp = dyn_cast<TFL::AbsOp>(userOp)) {
      // Get the maximum floating point output of AbsOp
      double fOutputMax = std::max(std::abs(fInputMin), std::abs(fInputMax));
      // Get the minimum floating point output of AbsOp
      double fOutputMin = 0.0;
      if (qMax - inputZeroPoint < 0) {
        fOutputMin = fInputMax;
      }
      int64_t outputZeroPoint;
      double outputScale;
      calculateOutputScaleAndZeroPoint(
        fOutputMax, fOutputMin, qMax, qMin, &outputZeroPoint, &outputScale);

      UniformQuantizedType newAbsResultQType = UniformQuantizedType::get(
        true, rewriter.getIntegerType(8), rewriter.getF32Type(),
        outputScale, outputZeroPoint, 
        QuantizedType::getDefaultMinimumForInteger(/*isSigned=*/true, 8),
        QuantizedType::getDefaultMaximumForInteger(/*isSigned=*/true, 8));

      auto newAbsResultType = RankedTensorType::get(
          inputType.getShape(), newAbsResultQType, originalUnaryOutputType.getEncoding());

      newUnaryOpResult =
          rewriter.create<TFL::AbsOp>(loc, newAbsResultType, input);
    } else if (auto negOp = dyn_cast<TFL::NegOp>(userOp)) {
      // NegOp require input and output type the same
      newUnaryOpResult =
          rewriter.create<TFL::NegOp>(loc, inputType, input);
    } else if (auto sumOp = dyn_cast<TFL::SumOp>(userOp)) {
      auto axes = sumOp.getAxes();
      auto keepDim = sumOp.getKeepDimsAttr();

      UniformQuantizedType newSumResultQType = UniformQuantizedType::get(
        true, rewriter.getIntegerType(8), rewriter.getF32Type(),
        inputScale, inputZeroPoint, 
        QuantizedType::getDefaultMinimumForInteger(/*isSigned=*/true, 8),
        QuantizedType::getDefaultMaximumForInteger(/*isSigned=*/true, 8));

      auto newSumResultType = RankedTensorType::get(
          originalUnaryOutputType.getShape(),
          newSumResultQType, originalUnaryOutputType.getEncoding());

      newUnaryOpResult =
          rewriter.create<TFL::SumOp>(
            loc, newSumResultType, input, axes, keepDim);
    } else {
      // This should not happen as we checked the op type earlier
      return failure();
    }

    // Create a new Dequantize operation after the unary operation
    auto newDequantOp = rewriter.create<TFL::DequantizeOp>(
        dequantOp.getLoc(), originalUnaryOutputType, newUnaryOpResult);

    // Replace the original user operation's result with the new dequant
    // result
    rewriter.replaceOp(userOp, newDequantOp.getResult());

    // Remove the original dequantOp
    rewriter.eraseOp(dequantOp);

    return success();
  }
};

struct MoveDequantForwardOverSameInputOpPattern
    : public OpRewritePattern<TFL::DequantizeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TFL::DequantizeOp dequantOp,
                                PatternRewriter &rewriter) const override {
    Operation* userOp = nullptr;
    func::ReturnOp returnOp = nullptr;
    // Ensure the DequantizeOp has a single use, we can accept if other use is ReturnOp
    for (auto *user : dequantOp.getResult().getUsers()) {
      if (isa<TFL::MulOp>(user) && (userOp == nullptr || userOp == user)) // TODO: add more qualify ops
        userOp = user;
      else if (isa<func::ReturnOp>(user) && returnOp == nullptr)
        returnOp = dyn_cast<func::ReturnOp>(user);
      else{
        return failure();
      }
    }

    if (userOp == nullptr) return failure();

    if (auto mulOp = dyn_cast<TFL::MulOp>(userOp)) {
      if (mulOp.getRhs() != mulOp.getLhs())
        return failure();
    }

    if (returnOp) {
      // Verify that returnOp belongs to the entry function
      auto funcOp = returnOp->getParentOfType<func::FuncOp>();
      auto module = funcOp->getParentOfType<ModuleOp>();
      if (!funcOp || !module) return failure();
    }

    // Get input scale and zero point
    RankedTensorType inputType =
        dequantOp.getInput().getType().dyn_cast<RankedTensorType>();
    auto inputQType =
        inputType.getElementType().dyn_cast<mlir::quant::UniformQuantizedType>();
    double inputScale = inputQType.getScale();
    int64_t inputZeroPoint = inputQType.getZeroPoint();

    // Get the dequantized input
    int64_t qMin = QuantizedType::getDefaultMinimumForInteger(/*isSigned=*/true, 8);
    int64_t qMax = QuantizedType::getDefaultMaximumForInteger(/*isSigned=*/true, 8);
    double fInputMin = static_cast<double>((qMin - inputZeroPoint) * inputScale);
    double fInputMax = static_cast<double>((qMax - inputZeroPoint) * inputScale);

    Value newOpResult;
    auto loc = userOp->getLoc();
    auto input = dequantOp.getInput();

    // Retrieve the original user operation's output type
    auto originalOutputType =
        userOp->getResult(0).getType().dyn_cast<RankedTensorType>();
    if (!originalOutputType)
      return failure();

    if (auto mulOp = dyn_cast<TFL::MulOp>(userOp)) {
      // Get the maximum floating point output of MulOp
      double fOutputMax = std::max(fInputMin*fInputMin, fInputMax*fInputMax);
      // Get the minimum floating point output of MulOp
      double fOutputMin = std::min(fInputMin*fInputMin, fInputMax*fInputMax);
      int64_t outputZeroPoint;
      double outputScale;
      calculateOutputScaleAndZeroPoint(
        fOutputMax, fOutputMin, qMax, qMin, &outputZeroPoint, &outputScale);

      UniformQuantizedType newMulResultQType = UniformQuantizedType::get(
        true, rewriter.getIntegerType(8), rewriter.getF32Type(),
        outputScale, outputZeroPoint, 
        QuantizedType::getDefaultMinimumForInteger(/*isSigned=*/true, 8),
        QuantizedType::getDefaultMaximumForInteger(/*isSigned=*/true, 8));

      auto mulOpOutputShape = mulOp.getResult().getType().getShape();
      auto newMulResultType = RankedTensorType::get(
          mulOpOutputShape, newMulResultQType, originalOutputType.getEncoding());

      newOpResult =
          rewriter.create<TFL::MulOp>(loc, newMulResultType,
            input, input, mulOp.getFusedActivationFunction());
    } else {
      // This should not happen as we checked the op type earlier
      return failure();
    }

    // Create a new Dequantize operation after the user operation
    auto newDequantOp = rewriter.create<TFL::DequantizeOp>(
        dequantOp.getLoc(), originalOutputType, newOpResult);

    // Replace the original user operation's result with the new dequant
    // result
    rewriter.replaceOp(userOp, newDequantOp.getResult());

    // Remove the original dequantOp
    rewriter.eraseOp(dequantOp);

    return success();
  }
};

// Move quantize backward through rank0 MulOp and replace rank0 MulOp with XC_no_op
struct MoveQuantBackwardRank0MulOpPattern
    : public OpRewritePattern<TFL::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TFL::MulOp mulOp,
                                PatternRewriter &rewriter) const override {

    if (!mulOp->hasOneUse())
      return failure();

    // Ensure MulOp didn't fuse with activation function
    if (mulOp.getFusedActivationFunction() != "NONE")
      return failure();

    auto userOp = *mulOp->getUsers().begin();
    auto quantOp = dyn_cast<TFL::QuantizeOp>(userOp);
    if (!quantOp)
      return failure();

    bool lhsIsRank0Const = mulOp.getLhs().getDefiningOp() && 
                           (dyn_cast<TFL::ConstOp>(mulOp.getLhs().getDefiningOp()) ||
                            dyn_cast<arith::ConstantOp>(mulOp.getLhs().getDefiningOp()));
    bool rhsIsRank0Const = mulOp.getRhs().getDefiningOp() && 
                           (dyn_cast<TFL::ConstOp>(mulOp.getRhs().getDefiningOp()) ||
                            dyn_cast<arith::ConstantOp>(mulOp.getRhs().getDefiningOp()));

    if (!(lhsIsRank0Const || rhsIsRank0Const))
      return failure();

    auto lhs = lhsIsRank0Const ? mulOp.getRhs() : mulOp.getLhs();
    auto rhs = lhsIsRank0Const ? mulOp.getLhs() : mulOp.getRhs();

    // Get rank0 multiplier
    auto rhsDefOp = rhs.getDefiningOp();
    if (!rhsDefOp) return failure();
    float multiplier = 0.0f;

    if (auto tflConst = dyn_cast<TFL::ConstOp>(rhsDefOp)) {
      auto denseAttr = tflConst.getValue().cast<DenseElementsAttr>();
      multiplier = denseAttr.getSplatValue<float>();
    } else if (auto arithConst = dyn_cast<arith::ConstantOp>(rhsDefOp)) {
      auto attr = arithConst.getValue();
      if (auto denseAttr = attr.dyn_cast<DenseElementsAttr>()) {
        multiplier = denseAttr.getSplatValue<float>();
      } else if (auto floatAttr = attr.dyn_cast<FloatAttr>()) {
        multiplier = floatAttr.getValueAsDouble();
      } else {
        return failure();
      }
    } else {
      return failure();
    }

    RankedTensorType quantInputType =
        quantOp.getInput().getType().dyn_cast<RankedTensorType>();
    if (!quantInputType)
      return failure();

    RankedTensorType quantOutputType =
        quantOp.getResult().getType().dyn_cast<RankedTensorType>();
    if (!quantOutputType)
      return failure();

    // Pattern rewrite for UniformQuantizedType
    if (auto outputQType = quantOutputType.getElementType().dyn_cast<quant::UniformQuantizedType>()) {
      double outputScale = outputQType.getScale();
      int64_t outputZeroPoint = outputQType.getZeroPoint();

      UniformQuantizedType newQType = UniformQuantizedType::get(
        true, outputQType.getStorageType(), rewriter.getF32Type(),
        outputScale/multiplier, outputZeroPoint,
        outputQType.getStorageTypeMin(),
        outputQType.getStorageTypeMax());

      auto newResultType = RankedTensorType::get(
          quantOutputType.getShape(), newQType);

      // Create new Quantize op
      auto newQuantOp = rewriter.create<TFL::QuantizeOp>(
          mulOp.getLoc(), quantOutputType, lhs, TypeAttr::get(quantOutputType));

      // Create new xc_no_op
      auto xcNoOp =
          rewriter.create<NoOp>(quantOp.getLoc(), newResultType, newQuantOp.getResult());

      rewriter.replaceOp(quantOp, xcNoOp.getResult());

      return success();
    }
    // TODO: Pattern rewrite for UniformQuantizedPerAxisType

    return failure();
  }
};

// Fold Dequant -> Quant into Quant
struct FoldDequantQuantPairPattern
    : public OpRewritePattern<TFL::DequantizeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TFL::DequantizeOp dequantOp,
                                PatternRewriter &rewriter) const override {
    // Ensure the DequantizeOp has a single use
    if (!dequantOp->hasOneUse())
      return failure();
    // Ensure after DequantizeOp is QuantizeOp
    TFL::QuantizeOp quantOp = dyn_cast_or_null<TFL::QuantizeOp>(*dequantOp->getUsers().begin());
    if (!quantOp)
      return failure();

    Value input = dequantOp.getInput();
    Type outputType = quantOp.getResult().getType();
    if (input.getType() == outputType) {
      rewriter.replaceOp(quantOp, input);
    } else {
      auto newQuantOp = rewriter.create<TFL::QuantizeOp>(
          dequantOp.getLoc(), outputType, input, TypeAttr::get(outputType));
      rewriter.replaceOp(quantOp, newQuantOp.getResult());
    }

    // Remove the dequant ops
    rewriter.eraseOp(dequantOp);

    return success();
  }
};

void OptimizeUnaryFloatOp::runOnOperation() {
  auto *ctx = &getContext();
  func::FuncOp func = getOperation();

  RewritePatternSet patterns(ctx);

  patterns.insert<MoveDequantForwardOverUnaryOpPattern>(ctx);
  patterns.insert<MoveDequantForwardOverSameInputOpPattern>(ctx);
  patterns.insert<MoveQuantBackwardRank0MulOpPattern>(ctx);
  patterns.insert<FoldDequantQuantPairPattern>(ctx);

  (void)applyPatternsAndFoldGreedily(func, std::move(patterns));
}
} // namespace

// Creates an instance of the OptimizeUnaryFloatOp pass.
std::unique_ptr<OperationPass<func::FuncOp>> createOptimizeUnaryFloatOpPass() {
  return std::make_unique<OptimizeUnaryFloatOp>();
}

static PassRegistration<OptimizeUnaryFloatOp> pass;

} // namespace mlir::xcore
