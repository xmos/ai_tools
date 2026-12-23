// RUN: xcore-opt --mlir-io %s --xcore-optimize-unary-float-op | FileCheck %s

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