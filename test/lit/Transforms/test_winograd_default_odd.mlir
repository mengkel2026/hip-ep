// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The gate changes profitability, not the NCHW instance rule.
// RUN: hip-mlir-opt %s --split-input-file --hip-default-winograd-conv | FileCheck %s --implicit-check-not="_nhwc = true" --implicit-check-not="odd_class = true"
// RUN: hip-mlir-opt %s --split-input-file --hip-default-winograd-conv="gate=none" | FileCheck %s --implicit-check-not="_nhwc = true" --implicit-check-not="odd_class = true"

// Odd H alone suffices. C divisible by 16 keeps the eight-wave instance.
// CHECK-LABEL: func.func @odd_height
// CHECK: hip.winograd_conv(
// CHECK-SAME: odd_class = true
// CHECK-SAME: waves = 8 : i64
func.func @odd_height(%ctx: !hip.context, %x: tensor<25x128x9x8xf16>,
                      %b: tensor<480xf16>) -> tensor<25x480x9x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<480x128x3x3xf16>} : tensor<480x128x3x3xf16>
  %i = tensor.empty() : tensor<25x480x9x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<25x128x9x8xf16>,
      tensor<480x128x3x3xf16>, tensor<480xf16>) outs(%i : tensor<25x480x9x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<25x480x9x8xf16>
  return %c : tensor<25x480x9x8xf16>
}

// -----

// Odd W at the eight-wave threshold (25 * 125 * 480 = 1500000).
// Only the odd class needs four waves for this C. Without bias or with
// K not divisible by 8, keep the general eight-wave instance.
// CHECK-LABEL: func.func @odd_width
// CHECK: hip.winograd_conv(
// CHECK-SAME: fold_at_end = true
// CHECK-SAME: input_guard_bytes = 16 : i64
// CHECK-SAME: odd_class = true
// CHECK-SAME: shape_class = true
// CHECK-SAME: waves = 4 : i64
// CHECK: hip.winograd_conv(
// CHECK-SAME: waves = 8 : i64
// CHECK: hip.winograd_conv(
// CHECK-SAME: waves = 8 : i64
func.func @odd_width(%ctx: !hip.context, %x: tensor<25x125x8x9xf16>,
                     %b: tensor<480xf16>, %b1: tensor<481xf16>)
    -> (tensor<25x480x8x9xf16>, tensor<25x480x8x9xf16>, tensor<25x481x8x9xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<480x125x3x3xf16>} : tensor<480x125x3x3xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<481x125x3x3xf16>} : tensor<481x125x3x3xf16>
  %i = tensor.empty() : tensor<25x480x8x9xf16>
  %i1 = tensor.empty() : tensor<25x481x8x9xf16>
  %odd = hip.conv(%ctx) ins(%x, %w, %b : tensor<25x125x8x9xf16>,
      tensor<480x125x3x3xf16>, tensor<480xf16>) outs(%i : tensor<25x480x8x9xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<25x480x8x9xf16>
  %no_bias = hip.conv(%ctx) ins(%x, %w : tensor<25x125x8x9xf16>,
      tensor<480x125x3x3xf16>) outs(%i : tensor<25x480x8x9xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<25x480x8x9xf16>
  %unaligned_k = hip.conv(%ctx) ins(%x, %w1, %b1 : tensor<25x125x8x9xf16>,
      tensor<481x125x3x3xf16>, tensor<481xf16>) outs(%i1 : tensor<25x481x8x9xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<25x481x8x9xf16>
  return %odd, %no_bias, %unaligned_k : tensor<25x480x8x9xf16>, tensor<25x480x8x9xf16>, tensor<25x481x8x9xf16>
}

// -----

// The same non-C16 shape with even sides needs no odd-class fallback.
// CHECK-LABEL: func.func @even
// CHECK: hip.winograd_conv(
// CHECK-SAME: waves = 8 : i64
func.func @even(%ctx: !hip.context, %x: tensor<25x125x8x8xf16>,
                %b: tensor<480xf16>) -> tensor<25x480x8x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<480x125x3x3xf16>} : tensor<480x125x3x3xf16>
  %i = tensor.empty() : tensor<25x480x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<25x125x8x8xf16>,
      tensor<480x125x3x3xf16>, tensor<480xf16>) outs(%i : tensor<25x480x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<25x480x8x8xf16>
  return %c : tensor<25x480x8x8xf16>
}
