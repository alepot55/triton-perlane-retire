// Run with the plugin loaded (needs a TRITON_EXT_ENABLED libtriton):
// RUN: TRITON_PLUGIN_PATHS=%plugin_lib triton-opt %s -split-input-file -nv-per-lane-loop-retirement -verify-diagnostics | FileCheck %s

// A lock-step while-loop latch: per-lane predicate, zext, warp redux.max,
// compare-with-zero, conditional branch. The pass must verify safety, branch
// on the per-lane predicate, delete the redux, capture activemask in the
// preheader, and reconverge at the exit.
//   %acc is live-out and frozen (add of select(pred, x, 0));
//   %j feeds the predicate and is a monotone +1 induction.

// CHECK-LABEL: @retire_simple
llvm.func @retire_simple(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  // CHECK: [[AM:%.*]] = llvm.inline_asm has_side_effects {{.*}}"activemask.b32 $0;", "=r"
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  // CHECK: [[PRED:%.*]] = llvm.icmp "slt"
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // CHECK: llvm.cond_br [[PRED]], ^bb2, ^bb3
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %pred, %j, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK: ^bb3:
  // CHECK-NEXT: nvvm.bar.warp.sync [[AM]]
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// An add-reduction latch (`tl.sum(pred) > 0`) is also "any lane active"
// over the {0,1} range and must be rewritten too.

// CHECK-LABEL: @retire_sum_latch
llvm.func @retire_sum_latch(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  llvm.br ^header(%c0 : i32)
^header(%j: i32):
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync add %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // CHECK: llvm.cond_br %{{[0-9]+}}, ^bb2, ^bb3
  // expected-remark @below {{applying per-lane loop retirement (verified: 0 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn : i32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  llvm.store %c1, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Negative: a warp-collective (shfl) in the body -- a retired lane could no
// longer participate. The loop must be left untouched.

// CHECK-LABEL: @keep_collective_body
llvm.func @keep_collective_body(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %c31 = llvm.mlir.constant(31 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: the loop has an operation that needs other lanes or that is not known to be pure}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %shfl = nvvm.shfl.sync bfly %mask, %acc, %c1, %c31 : i32 -> i32
  %accn = llvm.add %acc, %shfl : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Negative (soundness verifier, live-out): %acc is live-out but its update
// is NOT frozen on inactive iterations (unmasked accumulation) -- under
// lock-step an inactive lane would keep accumulating; a retired lane would
// not. Must be refused.

// CHECK-LABEL: @keep_unfrozen_liveout
llvm.func @keep_unfrozen_liveout(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %accn = llvm.add %acc, %j : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Negative (soundness verifier, monotonicity): the predicate compares two
// carried values that BOTH move (%j grows, %k shrinks toward %j from
// above... here %k also updated unmasked). Once false it could become true
// again under lock-step; a retired lane cannot come back. Must be refused.

// CHECK-LABEL: @keep_nonmonotone_pred
llvm.func @keep_nonmonotone_pred(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %cm1 = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %trip : i32, i32)
^header(%j: i32, %k: i32):
  %pred = llvm.icmp "slt" %j, %k : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: the loop condition of a lane could become true again}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %jn = llvm.add %j, %c1 : i32
  %kn = llvm.add %k, %c1 : i32
  llvm.br ^header(%jn, %kn : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %j, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Negative: reduction kind min is not an "any lane active" test. Left
// untouched.

// CHECK-LABEL: @keep_min_redux
llvm.func @keep_min_redux(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  llvm.br ^header(%c0 : i32)
^header(%j: i32):
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync min %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  llvm.cond_br %any, ^body, ^exit
^body:
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn : i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %j, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Negative: partial member mask -- the loop already executes under known
// divergence this rewrite does not model. Left untouched.

// CHECK-LABEL: @keep_partial_mask
llvm.func @keep_partial_mask(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  llvm.br ^header(%c0 : i32)
^header(%j: i32):
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(65535 : i32) : i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  llvm.cond_br %any, ^body, ^exit
^body:
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn : i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %j, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Negative: a second (side) exit from the loop body -- retired lanes could
// bypass the reconvergence point. Left untouched.

// CHECK-LABEL: @keep_side_exit
llvm.func @keep_side_exit(%trip: i32, %flag: i1, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: the loop has another exit or entry}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %jn = llvm.add %j, %c1 : i32
  llvm.cond_br %flag, ^exit, ^back
^back:
  llvm.br ^header(%jn, %acc : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The shape Triton's tile lowering actually produces: loop-carried scalars
// packed in struct-typed block arguments, projected with extractvalue and
// rebuilt with insertvalue on the back edge. The verifier must see through
// the projections: %acc's field is frozen (add of select(pred, x, 0)),
// %j's field is a monotone +1 induction feeding the predicate.

// CHECK-LABEL: @retire_struct_carried
llvm.func @retire_struct_carried(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %u = llvm.mlir.undef : !llvm.struct<(i32)>
  %init = llvm.insertvalue %c0, %u[0] : !llvm.struct<(i32)>
  // CHECK: llvm.inline_asm has_side_effects {{.*}}"activemask.b32 $0;", "=r"
  llvm.br ^header(%init, %init : !llvm.struct<(i32)>, !llvm.struct<(i32)>)
^header(%acc: !llvm.struct<(i32)>, %j: !llvm.struct<(i32)>):
  %jv = llvm.extractvalue %j[0] : !llvm.struct<(i32)>
  // CHECK: [[PRED:%.*]] = llvm.icmp "slt"
  %pred = llvm.icmp "slt" %jv, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // CHECK: llvm.cond_br [[PRED]], ^bb2, ^bb3
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %pred, %jv, %c0 : i1, i32
  %av = llvm.extractvalue %acc[0] : !llvm.struct<(i32)>
  %an = llvm.add %av, %inc : i32
  %accn = llvm.insertvalue %an, %u[0] : !llvm.struct<(i32)>
  %jn = llvm.add %jv, %c1 : i32
  %jpack = llvm.insertvalue %jn, %u[0] : !llvm.struct<(i32)>
  llvm.br ^header(%accn, %jpack : !llvm.struct<(i32)>, !llvm.struct<(i32)>)
^exit:
  // CHECK: ^bb3:
  // CHECK-NEXT: nvvm.bar.warp.sync
  %res = llvm.extractvalue %acc[0] : !llvm.struct<(i32)>
  llvm.store %res, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The code after the loop reads the header's own projection of the counter,
// as it does once CSE has run. Every lane must see the warp's last value, so
// a counter that keeps moving in idle lanes is not frozen.

// CHECK-LABEL: @keep_header_liveout
llvm.func @keep_header_liveout(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %u = llvm.mlir.undef : !llvm.struct<(i32)>
  %init = llvm.insertvalue %c0, %u[0] : !llvm.struct<(i32)>
  llvm.br ^header(%init : !llvm.struct<(i32)>)
^header(%j: !llvm.struct<(i32)>):
  %jv = llvm.extractvalue %j[0] : !llvm.struct<(i32)>
  %pred = llvm.icmp "slt" %jv, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %jn = llvm.add %jv, %c1 : i32
  %jpack = llvm.insertvalue %jn, %u[0] : !llvm.struct<(i32)>
  llvm.br ^header(%jpack : !llvm.struct<(i32)>)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %jv, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The header runs on every iteration too: a shuffle in it needs all 32 lanes.
// Each lane has its own sum.

// CHECK-LABEL: @keep_header_collective
llvm.func @keep_header_collective(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %c31 = llvm.mlir.constant(31 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %shfl = nvvm.shfl.sync bfly %mask, %acc, %c1, %c31 : i32 -> i32
  %pred = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %pred : i1 to i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: the loop has an operation that needs other lanes or that is not known to be pure}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %pred, %shfl, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Two conditions joined: `(j < trip) & ~found`. The flag is set under the lane
// condition, so once the condition is false neither part can become true.

// CHECK-LABEL: @retire_joined
llvm.func @retire_joined(%trip: i32, %key: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  %false = llvm.mlir.constant(false) : i1
  %true = llvm.mlir.constant(true) : i1
  llvm.br ^header(%c0, %false : i32, i1)
^header(%j: i32, %found: i1):
  %in = llvm.icmp "slt" %j, %trip : i32
  %not = llvm.xor %found, %true : i1
  %active = llvm.and %in, %not : i1
  %z = llvm.zext %active : i1 to i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %hit = llvm.icmp "eq" %j, %key : i32
  %new = llvm.and %active, %hit : i1
  %foundn = llvm.or %found, %new : i1
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %foundn : i32, i1)
^exit:
  // CHECK: nvvm.bar.warp.sync
  %res = llvm.zext %found : i1 to i32
  llvm.store %res, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The update is masked with one half of the condition. The lane is inactive as
// soon as the other half is false, and Triton goes on adding.

// CHECK-LABEL: @keep_partly_masked
llvm.func @keep_partly_masked(%trip: i32, %key: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0, %c0 : i32, i32, i32)
^header(%j: i32, %acc: i32, %f: i32):
  %in = llvm.icmp "slt" %j, %trip : i32
  %small = llvm.icmp "slt" %f, %key : i32
  %active = llvm.and %in, %small : i1
  %z = llvm.zext %active : i1 to i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %in, %j, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %fn = llvm.select %active, %accn, %f : i1, i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn, %fn : i32, i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// A tile of 64: two elements in a lane, which leaves when both are done. Each
// sum is masked with the condition of its own element.

// CHECK-LABEL: @retire_two_elements
llvm.func @retire_two_elements(%trip: i32, %trip2: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0, %c0 : i32, i32, i32)
^header(%j: i32, %acc: i32, %acc2: i32):
  %active = llvm.icmp "slt" %j, %trip : i32
  %active2 = llvm.icmp "slt" %j, %trip2 : i32
  %z1 = llvm.zext %active : i1 to i32
  %z2 = llvm.zext %active2 : i1 to i32
  %z = llvm.intr.smax(%z1, %z2) : (i32, i32) -> i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 2 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %j, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %inc2 = llvm.select %active2, %j, %c0 : i1, i32
  %acc2n = llvm.add %acc2, %inc2 : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn, %acc2n : i32, i32, i32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.store %acc2, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// `while tl.min(done) == 0`: some lane is not done.

// CHECK-LABEL: @retire_min_latch
llvm.func @retire_min_latch(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %done = llvm.icmp "sge" %j, %trip : i32
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %done : i1 to i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync min %z, %mask : i32 -> i32
  %any = llvm.icmp "eq" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %j, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// `acc += tl.load(p + j, mask=active, other=0)`: with the mask off the load
// gives 0, and the sum does not change.

// CHECK-LABEL: @retire_masked_load
llvm.func @retire_masked_load(%trip: i32, %in: !llvm.ptr<1>, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %p = llvm.getelementptr %in[%j] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i32
  %v = llvm.inline_asm has_side_effects asm_dialect = att "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b" %p, %active : (!llvm.ptr<1>, i1) -> i32
  %accn = llvm.add %acc, %v : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The same load with `other=1` adds 1 in every iteration that the lane waits.

// CHECK-LABEL: @keep_masked_load_other
llvm.func @keep_masked_load_other(%trip: i32, %in: !llvm.ptr<1>, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %p = llvm.getelementptr %in[%j] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i32
  %v = llvm.inline_asm has_side_effects asm_dialect = att "mov.u32 $0, 0x1;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b" %p, %active : (!llvm.ptr<1>, i1) -> i32
  %accn = llvm.add %acc, %v : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// A mask that can be on while the lane is inactive.

// CHECK-LABEL: @keep_load_with_another_mask
llvm.func @keep_load_with_another_mask(%trip: i32, %on: i1, %in: !llvm.ptr<1>, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %p = llvm.getelementptr %in[%j] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i32
  %v = llvm.inline_asm has_side_effects asm_dialect = att "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b" %p, %on : (!llvm.ptr<1>, i1) -> i32
  %accn = llvm.add %acc, %v : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// A sum of floats that starts from 0.0 is never -0.0, so adding 0.0 to it gives
// the same bits.

// CHECK-LABEL: @retire_float_sum
llvm.func @retire_float_sum(%trip: i32, %x: f32, %start: f32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  %zero = llvm.mlir.constant(0.0 : f32) : f32
  llvm.br ^header(%c0, %zero : i32, f32)
^header(%j: i32, %acc: f32):
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %x, %zero : i1, f32
  %accn = llvm.fadd %acc, %inc : f32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, f32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  llvm.store %acc, %out : f32, !llvm.ptr<1>
  llvm.return
}

// -----

// This one starts from a value that can be -0.0, and -0.0 + 0.0 is 0.0.

// CHECK-LABEL: @keep_float_sum_from_memory
llvm.func @keep_float_sum_from_memory(%trip: i32, %x: f32, %start: f32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  %zero = llvm.mlir.constant(0.0 : f32) : f32
  llvm.br ^header(%c0, %start : i32, f32)
^header(%j: i32, %acc: f32):
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %x, %zero : i1, f32
  %accn = llvm.fadd %acc, %inc : f32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, f32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : f32, !llvm.ptr<1>
  llvm.return
}

// -----

// An unsigned counter that goes down in idle lanes passes zero, and the lane is
// active again. Version 0.1 of the pass rewrote this loop.

// CHECK-LABEL: @keep_unsigned_down
llvm.func @keep_unsigned_down(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%trip, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %active = llvm.icmp "ugt" %j, %c0 : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: the loop condition of a lane could become true again}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %j, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %jn = llvm.add %j, %mask : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// `bits &= bits - 1` keeps zero at zero.

// CHECK-LABEL: @retire_bits
llvm.func @retire_bits(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%trip, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %active = llvm.icmp "ne" %j, %c0 : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK-NOT: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %j, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %less = llvm.add %j, %mask : i32
  %jn = llvm.and %j, %less : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The counter reaches the code after the loop as an argument of its block.
// Version 0.1 of the pass missed that.

// CHECK-LABEL: @keep_exit_argument
llvm.func @keep_exit_argument(%trip: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  // CHECK: nvvm.redux.sync
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit(%j : i32)
^body:
  %inc = llvm.select %active, %j, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %accn : i32, i32)
^exit(%last: i32):
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %last, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// A nested loop. Both are rewritten. Only the outer one needs a barrier: once
// its lanes are apart, those of the inner one need not meet.

// CHECK-LABEL: @retire_nested
llvm.func @retire_nested(%trip: i32, %end: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: activemask
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  // CHECK-NOT: nvvm.redux.sync
  // CHECK-NOT: activemask
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  llvm.br ^inner(%c0, %acc : i32, i32)
^inner(%k: i32, %sum: i32):
  %go = llvm.icmp "slt" %k, %end : i32
  %zi = llvm.zext %go : i1 to i32
  %ri = nvvm.redux.sync max %zi, %mask : i32 -> i32
  %anyi = llvm.icmp "sgt" %ri, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %anyi, ^step, ^after
^step:
  %both = llvm.and %go, %active : i1
  %inc = llvm.select %both, %k, %c0 : i1, i32
  %sumn = llvm.add %sum, %inc : i32
  %kn = llvm.add %k, %c1 : i32
  llvm.br ^inner(%kn, %sumn : i32, i32)
^after:
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %sum : i32, i32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The updates of the inner loop have no mask for the outer one. They need
// none: a lane that is inactive outside finds 0 < 0 and does not enter.

// CHECK-LABEL: @retire_not_entered
llvm.func @retire_not_entered(%trip: i32, %end: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %one = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  // CHECK: activemask
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  // CHECK-NOT: nvvm.redux.sync
  // CHECK-NOT: activemask
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %last = llvm.select %active, %end, %c0 : i1, i32
  llvm.br ^inner(%c0, %acc : i32, i32)
^inner(%k: i32, %sum: i32):
  %go = llvm.icmp "slt" %k, %last : i32
  %zi = llvm.zext %go : i1 to i32
  %ri = nvvm.redux.sync max %zi, %mask : i32 -> i32
  %anyi = llvm.icmp "sgt" %ri, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %anyi, ^step, ^after
^step:
  %inc = llvm.select %go, %one, %c0 : i1, i32
  %sumn = llvm.add %sum, %inc : i32
  %kn = llvm.add %k, %c1 : i32
  llvm.br ^inner(%kn, %sumn : i32, i32)
^after:
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %sum : i32, i32)
^exit:
  // CHECK: nvvm.bar.warp.sync
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Here it finds 0 < 1 and adds 1 to its sum. The inner loop is rewritten, the
// outer one is not.

// CHECK-LABEL: @keep_entered
llvm.func @keep_entered(%trip: i32, %end: i32, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %one = llvm.mlir.constant(1 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c0 : i32, i32)
^header(%j: i32, %acc: i32):
  // CHECK: nvvm.redux.sync
  %active = llvm.icmp "slt" %j, %trip : i32
  %z = llvm.zext %active : i1 to i32
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: a value read after the loop changes while its lane is inactive}}
  llvm.cond_br %any, ^body, ^exit
^body:
  // CHECK: activemask
  %last = llvm.select %active, %end, %c1 : i1, i32
  llvm.br ^inner(%c0, %acc : i32, i32)
^inner(%k: i32, %sum: i32):
  %go = llvm.icmp "slt" %k, %last : i32
  %zi = llvm.zext %go : i1 to i32
  %ri = nvvm.redux.sync max %zi, %mask : i32 -> i32
  %anyi = llvm.icmp "sgt" %ri, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %anyi, ^step, ^after
^step:
  %inc = llvm.select %go, %one, %c0 : i1, i32
  %sumn = llvm.add %sum, %inc : i32
  %kn = llvm.add %k, %c1 : i32
  llvm.br ^inner(%kn, %sumn : i32, i32)
^after:
  // CHECK: nvvm.bar.warp.sync
  %jn = llvm.add %j, %c1 : i32
  llvm.br ^header(%jn, %sum : i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// Two elements per lane, and the counter is stored in another layout: Triton
// shuffles it in every iteration. It is the same in all lanes, so each of them
// already has what the shuffle brings, whichever element `odd` picks.

// CHECK-LABEL: @retire_shared_counter
llvm.func @retire_shared_counter(%trip: i32, %lane: i32, %odd: i1, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %c31 = llvm.mlir.constant(31 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  %u = llvm.mlir.undef : !llvm.struct<(i32, i32)>
  %z0 = llvm.insertvalue %c0, %u[0] : !llvm.struct<(i32, i32)>
  %z1 = llvm.insertvalue %c0, %z0[1] : !llvm.struct<(i32, i32)>
  llvm.br ^header(%z1, %c0 : !llvm.struct<(i32, i32)>, i32)
^header(%j: !llvm.struct<(i32, i32)>, %acc: i32):
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: nvvm.redux.sync
  // CHECK: nvvm.bar.warp.sync
  %ja = llvm.extractvalue %j[0] : !llvm.struct<(i32, i32)>
  %jb = llvm.extractvalue %j[1] : !llvm.struct<(i32, i32)>
  %mine = llvm.select %odd, %ja, %jb : i1, i32
  %k = nvvm.shfl.sync idx %mask, %mine, %lane, %c31 : i32 -> i32
  %active = llvm.icmp "slt" %k, %trip : i32
  %z = llvm.zext %active : i1 to i32
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{applying per-lane loop retirement (verified: 1 live-out value(s) frozen on inactive iterations, predicate monotone)}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %k, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %jn = llvm.add %ja, %c1 : i32
  %n0 = llvm.insertvalue %jn, %u[0] : !llvm.struct<(i32, i32)>
  %n1 = llvm.insertvalue %jn, %n0[1] : !llvm.struct<(i32, i32)>
  llvm.br ^header(%n1, %accn : !llvm.struct<(i32, i32)>, i32)
^exit:
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}

// -----

// The two elements of the counter start apart, so what a lane receives depends
// on the element that the other lane picked. The shuffle has to stay.

// CHECK-LABEL: @keep_shuffled_counter
llvm.func @keep_shuffled_counter(%trip: i32, %lane: i32, %odd: i1, %out: !llvm.ptr<1>) {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %c31 = llvm.mlir.constant(31 : i32) : i32
  %mask = llvm.mlir.constant(-1 : i32) : i32
  llvm.br ^header(%c0, %c1, %c0 : i32, i32, i32)
^header(%ja: i32, %jb: i32, %acc: i32):
  // CHECK: nvvm.shfl.sync
  // CHECK: nvvm.redux.sync
  %mine = llvm.select %odd, %ja, %jb : i1, i32
  %k = nvvm.shfl.sync idx %mask, %mine, %lane, %c31 : i32 -> i32
  %active = llvm.icmp "slt" %k, %trip : i32
  %z = llvm.zext %active : i1 to i32
  %r = nvvm.redux.sync max %z, %mask : i32 -> i32
  %any = llvm.icmp "sgt" %r, %c0 : i32
  // expected-remark @below {{loop left as it is, all lanes run until the last one is done: the loop has an operation that needs other lanes or that is not known to be pure}}
  llvm.cond_br %any, ^body, ^exit
^body:
  %inc = llvm.select %active, %k, %c0 : i1, i32
  %accn = llvm.add %acc, %inc : i32
  %jan = llvm.add %ja, %c1 : i32
  %jbn = llvm.add %jb, %c1 : i32
  llvm.br ^header(%jan, %jbn, %accn : i32, i32, i32)
^exit:
  // CHECK-NOT: nvvm.bar.warp.sync
  llvm.store %acc, %out : i32, !llvm.ptr<1>
  llvm.return
}
