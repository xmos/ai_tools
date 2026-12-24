// RUN: xcore-opt --mlir-io %s --xcore-optimize-unary-float-op | FileCheck %s

// CHECK-LABEL: func.func @fold_dequant_mul_quant(
func.func @fold_dequant_mul_quant(%arg0: tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-128>>) -> (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.25:-64>>) {
  // CHECK-NEXT: [[DEQUANT_MUL_RESULT:%[0-9]+]] = "tfl.quantize"(%arg0)
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 5.000000e-01:-64>>
  // CHECK-NEXT: [[DEQUANT_MUL_NO_OP:%[0-9]+]] = "xc.no_op"([[DEQUANT_MUL_RESULT]])
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 1.000000e+00:-64>>
  // CHECK-NEXT: [[DEQUANT_MUL_STORAGE:%[0-9]+]] = "quant.scast"([[DEQUANT_MUL_NO_OP]])
  // CHECK-SAME: -> tensor<?x45x80x16xi8>
  // CHECK-NEXT: [[DEQUANT_MUL_RETURN:%[0-9]+]] = "quant.scast"([[DEQUANT_MUL_STORAGE]])
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 2.500000e-01:-64>>
  // CHECK-NEXT: return [[DEQUANT_MUL_RETURN]] :
  // CHECK-NEXT: }
  %0 = "tfl.dequantize"(%arg0) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-128>>) -> tensor<?x45x80x16xf32>
  %1 = arith.constant dense<2.0> : tensor<f32>
  %2 = "tfl.mul"(%0, %1) {fused_activation_function = "NONE"} : (tensor<?x45x80x16xf32>, tensor<f32>) -> tensor<?x45x80x16xf32>
  %3 = "tfl.quantize"(%2) {qtype = tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>} : (tensor<?x45x80x16xf32>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>
  %4 = "quant.scast"(%3) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>) -> tensor<?x45x80x16xi8>
  %5 = "quant.scast"(%4) : (tensor<?x45x80x16xi8>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.25:-64>>
  return %5 : tensor<?x45x80x16x!quant.uniform<i8:f32, 0.25:-64>>
}

// CHECK-LABEL: func.func @fold_mul_quant(
func.func @fold_mul_quant(%arg0: tensor<?x45x80x16xf32>) -> (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-64>>) {
  // CHECK-NEXT: [[MUL_RESULT:%[0-9]+]] = "tfl.quantize"(%arg0)
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 5.000000e-01:-64>>
  // CHECK-NEXT: [[MUL_NO_OP:%[0-9]+]] = "xc.no_op"([[MUL_RESULT]])
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 2.000000e+00:-64>>
  // CHECK-NEXT: [[MUL_STORAGE:%[0-9]+]] = "quant.scast"([[MUL_NO_OP]])
  // CHECK-SAME: -> tensor<?x45x80x16xi8>
  // CHECK-NEXT: [[MUL_RETURN:%[0-9]+]] = "quant.scast"([[MUL_STORAGE]])
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 1.250000e-01:-64>>
  // CHECK-NEXT: return [[MUL_RETURN]] :
  // CHECK-NEXT: }
  %0 = arith.constant dense<4.0> : tensor<f32>
  %1 = "tfl.mul"(%0, %arg0) {fused_activation_function = "NONE"} : (tensor<f32>, tensor<?x45x80x16xf32>) -> tensor<?x45x80x16xf32>
  %2 = "tfl.quantize"(%1) {qtype = tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>} : (tensor<?x45x80x16xf32>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>
  %3 = "quant.scast"(%2) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>) -> tensor<?x45x80x16xi8>
  %4 = "quant.scast"(%3) : (tensor<?x45x80x16xi8>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-64>>
  return %4 : tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-64>>
}

// CHECK-LABEL: func.func @fold_mul_quant_lhs_const(
func.func @fold_mul_quant_lhs_const(%arg0: tensor<?x45x80x16xf32>) -> (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-64>>) {
  // CHECK-NEXT: [[MUL_RESULT:%[0-9]+]] = "tfl.quantize"(%arg0)
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 5.000000e-01:-64>>
  // CHECK-NEXT: [[MUL_NO_OP:%[0-9]+]] = "xc.no_op"([[MUL_RESULT]])
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 2.000000e+00:-64>>
  // CHECK-NEXT: [[MUL_STORAGE:%[0-9]+]] = "quant.scast"([[MUL_NO_OP]])
  // CHECK-SAME: -> tensor<?x45x80x16xi8>
  // CHECK-NEXT: [[MUL_RETURN:%[0-9]+]] = "quant.scast"([[MUL_STORAGE]])
  // CHECK-SAME: -> tensor<?x45x80x16x!quant.uniform<i8:f32, 1.250000e-01:-64>>
  // CHECK-NEXT: return [[MUL_RETURN]] :
  // CHECK-NEXT: }
  %0 = arith.constant dense<4.0> : tensor<f32>
  %1 = "tfl.mul"(%arg0, %0) {fused_activation_function = "NONE"} : (tensor<?x45x80x16xf32>, tensor<f32>) -> tensor<?x45x80x16xf32>
  %2 = "tfl.quantize"(%1) {qtype = tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>} : (tensor<?x45x80x16xf32>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>
  %3 = "quant.scast"(%2) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.5:-64>>) -> tensor<?x45x80x16xi8>
  %4 = "quant.scast"(%3) : (tensor<?x45x80x16xi8>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-64>>
  return %4 : tensor<?x45x80x16x!quant.uniform<i8:f32, 0.125:-64>>
}

// CHECK-LABEL: fold_dq_pair_inout_same_qtype
func.func @fold_dq_pair_inout_same_qtype(%arg0: tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>) -> (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>) {
  // CHECK-NEXT: return %arg0 :
  %0 = "tfl.dequantize"(%arg0) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>) -> tensor<?x45x80x16xf32>
  %1 = "tfl.quantize"(%0) {qtype = tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>} : (tensor<?x45x80x16xf32>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>
  return %1 : tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>
}

// CHECK-LABEL: fold_dq_pair_inout_diff_qtype
func.func @fold_dq_pair_inout_diff_qtype(%arg0: tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418>>) -> (tensor<?x45x80x16x!quant.uniform<i16:f32, 0.13334976136684418>>) {
  // CHECK-NEXT: [[TYPE_RESULT:%[0-9]+]] = "tfl.quantize"(%arg0)
  // CHECK-NEXT: return [[TYPE_RESULT]] :
  // CHECK-NEXT: }
  %0 = "tfl.dequantize"(%arg0) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418>>) -> tensor<?x45x80x16xf32>
  %1 = "tfl.quantize"(%0) {qtype = tensor<?x45x80x16x!quant.uniform<i16:f32, 0.13334976136684418>>} : (tensor<?x45x80x16xf32>) -> tensor<?x45x80x16x!quant.uniform<i16:f32, 0.13334976136684418>>
  return %1 : tensor<?x45x80x16x!quant.uniform<i16:f32, 0.13334976136684418>>
}

// CHECK-LABEL: fold_dq_pair_inout_diff_zp
func.func @fold_dq_pair_inout_diff_zp(%arg0: tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>) -> (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-64>>) {
  // CHECK-NEXT: [[ZP_RESULT:%[0-9]+]] = "tfl.quantize"(%arg0)
  // CHECK-NEXT: return [[ZP_RESULT]] :
  // CHECK-NEXT: }
  %0 = "tfl.dequantize"(%arg0) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>) -> tensor<?x45x80x16xf32>
  %1 = "tfl.quantize"(%0) {qtype = tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-64>>} : (tensor<?x45x80x16xf32>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-64>>
  return %1 : tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-64>>
}

// CHECK-LABEL: fold_dq_pair_inout_diff_scale
func.func @fold_dq_pair_inout_diff_scale(%arg0: tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>) -> (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.25:-128>>) {
  // CHECK-NEXT: [[SCALE_RESULT:%[0-9]+]] = "tfl.quantize"(%arg0)
  // CHECK-NEXT: return [[SCALE_RESULT]] :
  // CHECK-NEXT: }
  %0 = "tfl.dequantize"(%arg0) : (tensor<?x45x80x16x!quant.uniform<i8:f32, 0.13334976136684418:-128>>) -> tensor<?x45x80x16xf32>
  %1 = "tfl.quantize"(%0) {qtype = tensor<?x45x80x16x!quant.uniform<i8:f32, 0.25:-128>>} : (tensor<?x45x80x16xf32>) -> tensor<?x45x80x16x!quant.uniform<i8:f32, 0.25:-128>>
  return %1 : tensor<?x45x80x16x!quant.uniform<i8:f32, 0.25:-128>>
}