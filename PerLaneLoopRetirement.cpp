//===- PerLaneLoopRetirement.cpp - retire lanes from divergent loops -----===//
//
// Triton lowers a loop whose trip count depends on the data, such as
//
//   while tl.max(active.to(tl.int32)) > 0: ...
//
// to a latch that the whole warp takes together:
//
//   ^header(...):
//     %z   = llvm.zext %active : i1 to i32
//     %r   = nvvm.redux.sync max %z, C(-1)       // over the 32 lanes
//     %any = llvm.icmp "sgt" %r, C(0)
//     llvm.cond_br %any, ^body, ^exit
//
// This pass branches on the condition of the lane instead, deletes the
// reduction, and brings the lanes that entered the loop back together with
// `nvvm.bar.warp.sync` at the exit.
//
// A lane that has left no longer runs the iterations it would have spent
// masked off. The pass rewrites a loop only if it can prove that those
// iterations change nothing the lane, or anyone else, can see. Write L for the
// condition of the lane: the comparison on the input of the reduction, so that
// `%any` is "L holds in some lane".
//
//  (1) Latch: `%any` is a comparison of a full-warp reduction with a constant
//      that is equivalent to "some lane satisfies the comparison".
//  (2) Body: every operation is a pure LLVM dialect operation, a load, a call
//      to a function of libdevice, or the reduction of a nested loop that is
//      itself rewritten. No stores, no atomics, no other communication.
//  (3) Structure: one preheader, one exit, which is the latch.
//  (4) Live-out: in an iteration where L is false, every value of the loop
//      that is read after it keeps its value.
//  (5) L is stable: once false, it stays false.
//
// (4) and (5) are one induction, over the iterations after the first in which
// L is false. Both are decided by evaluating the back edge symbolically under
// the assumption that L is false. L is kept in disjunctive normal form, a list
// of conjunctions of comparisons. This is what makes joined conditions and
// tiles with several elements per lane work:
//
//   * `select(c, x, y)` is `y` when c implies L, which holds when every
//     conjunction of c contains a conjunction of L;
//   * L stays false if each of its comparisons, once false, stays false,
//     because at least one comparison in every conjunction is false.
//
// A comparison stays false if its operands do not change, if they move away
// from each other by constant steps, or if the new operands decide it.
// Counters are assumed not to wrap around in signed arithmetic. For unsigned
// ones only steps away from zero are accepted.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "triton/Tools/PluginUtils.h"
#include "triton/Version.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SaveAndRestore.h"
#include <map>
#include <memory>
#include <set>

namespace mlir {
namespace triton {
namespace plugin {

#define GEN_PASS_DECL_NVPERLANELOOPRETIREMENT
#define GEN_PASS_DEF_NVPERLANELOOPRETIREMENT
#include "Passes.h.inc"

} // namespace plugin
} // namespace triton
} // namespace mlir

using namespace mlir;

namespace {

//===----------------------------------------------------------------------===//
// Small helpers
//===----------------------------------------------------------------------===//

// Bits of a scalar integer or float constant.
static std::optional<APInt> getConstBits(Value v) {
  if (auto zero = v.getDefiningOp<LLVM::ZeroOp>()) {
    if (v.getType().isIntOrFloat())
      return APInt::getZero(v.getType().getIntOrFloatBitWidth());
    return std::nullopt;
  }
  auto cst = v.getDefiningOp<LLVM::ConstantOp>();
  if (!cst || !v.getType().isIntOrFloat())
    return std::nullopt;
  if (auto i = dyn_cast<IntegerAttr>(cst.getValue()))
    return i.getValue().sextOrTrunc(v.getType().getIntOrFloatBitWidth());
  if (auto f = dyn_cast<FloatAttr>(cst.getValue()))
    return f.getValue().bitcastToAPInt();
  return std::nullopt;
}

static std::optional<int64_t> getConstInt(Value v) {
  if (!v.getType().isInteger())
    return std::nullopt;
  if (auto bits = getConstBits(v))
    return bits->getSExtValue();
  return std::nullopt;
}

// A load that Triton writes as inline assembly, with the value a lane gets
// when its mask is off:
//
//   mov.u32 $0, 0x0;  @$2 ld.global.b32 { $0 }, [ $1 + 0 ];
//
// `other[i]` is the value of result i with the mask off: bits, or an operand.
struct MaskedLoad {
  struct Other {
    std::optional<APInt> bits;
    int operand = -1;
  };
  int maskOperand = -1; // -1: not predicated
  SmallVector<Other, 2> other;
};

static std::optional<MaskedLoad> matchLoadAsm(LLVM::InlineAsmOp op) {
  unsigned numResults = 0;
  if (op->getNumResults() == 1) {
    auto st = dyn_cast<LLVM::LLVMStructType>(op->getResult(0).getType());
    numResults = st ? st.getBody().size() : 1;
  }
  if (numResults == 0)
    return std::nullopt;
  MaskedLoad load;
  load.other.resize(numResults);
  bool sawLoad = false;
  auto operandOf = [&](StringRef s) -> int {
    int n;
    if (!s.consume_front("$") || s.getAsInteger(10, n))
      return -1;
    n -= numResults;
    return n >= 0 && n < (int)op->getNumOperands() ? n : -1;
  };
  SmallVector<StringRef> statements;
  op.getAsmString().split(statements, ';');
  for (StringRef s : statements) {
    s = s.trim();
    if (s.empty())
      continue;
    if (s.starts_with("mov.")) {
      if (sawLoad)
        return std::nullopt;
      auto [lhs, rhs] = s.split(',');
      StringRef dst = lhs.rsplit(' ').second.trim();
      rhs = rhs.trim();
      unsigned k;
      if (!dst.consume_front("$") || dst.getAsInteger(10, k) ||
          k >= numResults)
        return std::nullopt;
      unsigned width = 0;
      StringRef type = lhs.split(' ').first.drop_front(4);
      if (type.empty() || type.drop_front(1).getAsInteger(10, width) || !width)
        return std::nullopt;
      if (rhs.starts_with("$")) {
        load.other[k].operand = operandOf(rhs);
        if (load.other[k].operand < 0)
          return std::nullopt;
      } else {
        APInt bits;
        if (rhs.getAsInteger(0, bits) || bits.getActiveBits() > width)
          return std::nullopt;
        load.other[k].bits = bits.zextOrTrunc(width);
      }
      continue;
    }
    if (s.starts_with("@")) {
      auto [guard, rest] = s.drop_front(1).split(' ');
      load.maskOperand = operandOf(guard);
      if (load.maskOperand < 0)
        return std::nullopt;
      s = rest.trim();
    }
    if (sawLoad || !s.starts_with("ld."))
      return std::nullopt;
    sawLoad = true;
  }
  if (!sawLoad)
    return std::nullopt;
  return load;
}

static bool isLibdeviceCall(LLVM::CallOp call) {
  auto callee = call.getCallee();
  return callee && callee->starts_with("__nv_") &&
         call->getNumResults() == 1 &&
         llvm::none_of(call->getOperandTypes(), [](Type t) {
           return isa<LLVM::LLVMPointerType>(t);
         });
}

// The value of the operation depends on its operands only.
static bool isPureOp(Operation *op) {
  if (!isa_and_nonnull<LLVM::LLVMDialect>(op->getDialect()))
    return false;
  if (auto call = dyn_cast<LLVM::CallOp>(op))
    return isLibdeviceCall(call);
  return op->getNumResults() == 1 && op->getNumRegions() == 0 &&
         isMemoryEffectFree(op) && !isa<LLVM::CallIntrinsicOp>(op);
}

// ... or on them and on memory. Memory does not change in the loops this pass
// accepts, as far as this warp is concerned.
static bool isPlainLoad(Operation *op) {
  if (auto load = dyn_cast<LLVM::LoadOp>(op))
    return !load.getVolatile_() &&
           load.getOrdering() == LLVM::AtomicOrdering::not_atomic;
  if (auto a = dyn_cast<LLVM::InlineAsmOp>(op))
    return matchLoadAsm(a).has_value();
  return false;
}

//===----------------------------------------------------------------------===//
// Symbolic values, comparisons, conditions
//===----------------------------------------------------------------------===//

// A scalar, as far as this pass needs to know it: a constant, a slot of the
// loop header (an argument, or a field of a struct-typed argument, which is
// how Triton carries the elements of a tile), or some other value.
struct Sym {
  enum Kind { Const, Slot, Other } kind = Other;
  APInt bits{1, 0};               // Const
  Value base;                     // Slot, Other
  SmallVector<int64_t, 2> path;   // Slot, Other: projection of a struct

  static Sym constant(APInt b) {
    Sym s;
    s.kind = Const;
    s.bits = std::move(b);
    return s;
  }
  bool isConst() const { return kind == Const; }
  bool isZero() const { return kind == Const && bits.isZero(); }
};

// `lhs < rhs` signed or unsigned, `lhs == rhs`, a comparison of floats, or a
// value of type i1. Every comparison of integers is one of the first three or
// its negation.
struct Atom {
  enum Kind { Eq, Slt, Ult, FCmp, Bool } kind;
  LLVM::FCmpPredicate fpred = LLVM::FCmpPredicate::_false;
  Sym lhs, rhs;
};

// An atom, or its negation: 2 * atom + negated.
using Literal = unsigned;
using Conjunction = SmallVector<Literal, 4>; // sorted, without repetitions
using Dnf = SmallVector<Conjunction, 4>;     // empty: false

constexpr size_t kMaxConjunctions = 64;
constexpr size_t kMaxLiterals = 24;
constexpr int kMaxDepth = 64;

// Values evaluated for one loop. Past this the loop is left alone.
constexpr unsigned kMaxSteps = 200'000;
// A counter that moves by at most this much needs two million iterations to
// wrap around.
constexpr int64_t kMaxStep = 1024;

// What is assumed while evaluating: that L is false, and that some literals
// are false.
struct Facts {
  bool laneInactive = false;
  SmallVector<Literal, 2> falseLiterals;
};

enum class Direction { Same, Up, Down, Unknown };

static Direction join(Direction a, Direction b) {
  if (a == Direction::Same)
    return b;
  if (b == Direction::Same || a == b)
    return a;
  return Direction::Unknown;
}
static Direction flip(Direction d) {
  if (d == Direction::Up)
    return Direction::Down;
  if (d == Direction::Down)
    return Direction::Up;
  return d;
}

//===----------------------------------------------------------------------===//
// The analysis of one loop
//===----------------------------------------------------------------------===//

// A loop that is already accepted: a lane runs its body while `input pred rhs`.
struct AcceptedLoop {
  NVVM::ReduxOp redux;
  LLVM::ICmpPredicate pred;
  APInt rhs{32, 0};
  Block *preheader = nullptr;
};
using AcceptedLoops = DenseMap<Block *, AcceptedLoop>; // by header

class LoopAnalysis {
public:
  LoopAnalysis(LLVM::CondBrOp latch, const AcceptedLoops &accepted)
      : latch(latch), accepted(accepted) {
    header = latch->getBlock();
    exitBlk = latch.getFalseDest();
  }

  // Runs all checks. On failure `why` says which one.
  bool verify(NVVM::ReduxOp redux, Value laneCmpInput,
              LLVM::ICmpPredicate lanePred, const APInt &laneRhs) {
    if (!structure())
      return fail("the loop has another exit or entry");
    if (!isBodySafe(redux))
      return false;
    findEqualSlots();
    plainValues.clear(); // some slots have another name now
    auto cond = compareDnf(lanePred, laneCmpInput, laneRhs, 0);
    if (!cond)
      return fail("the loop condition is too large");
    laneCond = std::move(*cond);
    for (const Conjunction &c : laneCond)
      for (Literal lit : c)
        if (!staysFalse(lit))
          return fail("the loop condition of a lane could become true again");
    return checkLiveOuts();
  }

  // The two blocks that enter the header, if the loop has the structure of (3)
  // and one back edge.
  std::optional<std::pair<Block *, Block *>> getEdges() {
    if (!structure() || latchPreds.size() != 1)
      return std::nullopt;
    return std::pair(preheader, latchPreds.front());
  }

  Block *getPreheader() const { return preheader; }
  bool contains(Block *b) const { return inLoop.contains(b); }
  unsigned getNumLiveOuts() const { return liveOuts; }
  StringRef getFailure() const { return why; }

private:
  bool fail(StringRef reason) {
    why = reason;
    return false;
  }

  //===--- structure and body ---------------------------------------------===//

  // The body is what the latch's true destination reaches without passing
  // through the header. The latch must be the only way out, and one edge must
  // come in: the exit synchronises the lanes of the `activemask` read on that
  // edge, so all of them must get to the exit.
  bool structure() {
    SmallVector<Block *, 8> worklist{latch.getTrueDest()};
    bool reachesHeader = false;
    if (latch.getTrueDest() == exitBlk)
      return false;
    while (!worklist.empty()) {
      Block *b = worklist.pop_back_val();
      if (b == header) {
        reachesHeader = true;
        continue;
      }
      if (b == exitBlk || b->getNumSuccessors() == 0)
        return false;
      if (!inLoop.insert(b).second)
        continue;
      bodyBlocks.push_back(b);
      llvm::append_range(worklist, b->getSuccessors());
    }
    if (!reachesHeader)
      return false;
    inLoop.insert(header);
    for (Block *pred : header->getPredecessors()) {
      if (inLoop.contains(pred))
        latchPreds.push_back(pred);
      else if (!preheader)
        preheader = pred;
      else
        return false;
    }
    return preheader && !latchPreds.empty() &&
           isa<LLVM::BrOp, LLVM::CondBrOp>(preheader->getTerminator()) &&
           llvm::count(preheader->getSuccessors(), header) == 1;
  }

  // Nothing in the loop needs another lane, and nothing is lost when a lane
  // skips the iterations it is masked off in.
  bool isBodySafe(NVVM::ReduxOp redux) {
    auto safe = [&](Operation &op) {
      if (&op == redux || isPureOp(&op) || isPlainLoad(&op))
        return true;
      if (auto it = accepted.find(op.getBlock()); it != accepted.end())
        if (it->second.redux == &op)
          return true;
      return isa<LLVM::BrOp, LLVM::CondBrOp, LLVM::SwitchOp>(op);
    };
    for (Block *b : inLoop)
      for (Operation &op : *b)
        if (!safe(op))
          return fail(isa<LLVM::StoreOp, LLVM::InlineAsmOp,
                          LLVM::AtomicRMWOp, LLVM::AtomicCmpXchgOp>(op)
                          ? "the loop writes to memory"
                          : "the loop has an operation that needs other lanes "
                            "or that is not known to be pure");
    return true;
  }

  // The operand that the terminator of `pred` passes for an argument of
  // `dest`, or null if there is not exactly one.
  static Value incoming(Block *pred, BlockArgument arg) {
    auto branch = dyn_cast<BranchOpInterface>(pred->getTerminator());
    if (!branch)
      return Value();
    Value found;
    for (unsigned i = 0, e = branch->getNumSuccessors(); i < e; ++i) {
      if (branch->getSuccessor(i) != arg.getOwner())
        continue;
      Value v = branch.getSuccessorOperands(i)[arg.getArgNumber()];
      if (!v || (found && found != v))
        return Value();
      found = v;
    }
    return found;
  }

  //===--- evaluation -----------------------------------------------------===//

  bool isInvariant(Value v) const {
    if (auto arg = dyn_cast<BlockArgument>(v))
      return !inLoop.contains(arg.getOwner());
    return !inLoop.contains(v.getDefiningOp()->getBlock());
  }

  // The same value in the same iteration.
  bool same(const Sym &a, const Sym &b, int depth = 0) {
    if (a.kind != b.kind)
      return false;
    if (a.isConst())
      return a.bits.getBitWidth() == b.bits.getBitWidth() && a.bits == b.bits;
    if (a.path == b.path && a.base == b.base)
      return true;
    if (a.kind == Sym::Slot || !a.path.empty() || !b.path.empty() || depth > 8)
      return false;
    // The same pure operation on the same operands.
    Operation *x = a.base.getDefiningOp(), *y = b.base.getDefiningOp();
    if (!x || !y || x->getName() != y->getName() || !isPureOp(x) || !isPureOp(y) ||
        a.base.getType() != b.base.getType() ||
        x->getNumOperands() != y->getNumOperands() ||
        x->getAttrDictionary() != y->getAttrDictionary() ||
        x->getPropertiesAsAttribute() != y->getPropertiesAsAttribute())
      return false;
    for (auto [p, q] : llvm::zip(x->getOperands(), y->getOperands()))
      if (p != q && !same(plain(p), plain(q), depth + 1))
        return false;
    return true;
  }

  // The value without assumptions. It is kept, unless it was asked for while
  // something it needs was still open.
  Sym plain(Value v) {
    auto it = plainValues.find(v);
    if (it != plainValues.end())
      return it->second;
    unsigned before = openQuestions;
    Sym s = Evaluator(*this, Facts{}).eval(v);
    if (openQuestions == before)
      plainValues.try_emplace(v, s);
    return s;
  }

  // Evaluates scalars under the assumptions in `facts`.
  class Evaluator {
  public:
    Evaluator(LoopAnalysis &loop, Facts facts)
        : loop(loop), facts(std::move(facts)) {}

    Sym eval(Value v) { return evalPath(v, {}); }

    // The scalar at `path` in `v`.
    Sym evalPath(Value v, SmallVector<int64_t, 2> path) {
      // Look through the plumbing that puts scalars into structs and vectors.
      for (;;) {
        Operation *def = v.getDefiningOp();
        if (!def)
          break;
        if (auto ev = dyn_cast<LLVM::ExtractValueOp>(def)) {
          path.insert(path.begin(), ev.getPosition().begin(),
                      ev.getPosition().end());
          v = ev.getContainer();
          continue;
        }
        if (auto iv = dyn_cast<LLVM::InsertValueOp>(def)) {
          ArrayRef<int64_t> pos = iv.getPosition();
          size_t n = std::min(pos.size(), path.size());
          if (pos.take_front(n) != ArrayRef(path).take_front(n)) {
            v = iv.getContainer();
            continue;
          }
          if (path.size() < pos.size())
            break; // part of the aggregate asked for
          path.erase(path.begin(), path.begin() + pos.size());
          v = iv.getValue();
          continue;
        }
        if (Value scalar = lookThroughVector(def)) {
          v = scalar;
          continue;
        }
        break;
      }
      auto key = std::make_pair(v.getAsOpaquePointer(),
                                std::vector<int64_t>(path.begin(), path.end()));
      auto it = memo.find(key);
      if (it != memo.end())
        return it->second;
      if (depth >= kMaxDepth || ++loop.steps > kMaxSteps)
        return other(v, path);
      ++depth;
      Sym result = compute(v, path, key);
      --depth;
      memo[key] = result;
      return result;
    }

    // Whether every conjunction has a literal that is false.
    bool isFalse(const Dnf &dnf) {
      return llvm::all_of(dnf, [&](const Conjunction &c) {
        if (facts.laneInactive &&
            llvm::any_of(loop.laneCond, [&](const Conjunction &l) {
              return std::includes(c.begin(), c.end(), l.begin(), l.end());
            }))
          return true;
        return llvm::any_of(c, [&](Literal lit) {
          return llvm::is_contained(facts.falseLiterals, lit) ||
                 decide(lit) == std::optional<bool>(false);
        });
      });
    }

    std::optional<bool> evalCondition(Value i1) {
      if (auto d = loop.dnf(i1, false, 0); d && isFalse(*d))
        return false;
      if (auto d = loop.dnf(i1, true, 0); d && isFalse(*d))
        return true;
      return std::nullopt;
    }

    // The value of a comparison whose operands are now known, if they are.
    std::optional<bool> decide(Literal lit) {
      const Atom a = loop.atoms[lit / 2];
      if (a.kind == Atom::Bool || deciding)
        return std::nullopt;
      deciding = true;
      Sym l = revisit(a.lhs), r = revisit(a.rhs);
      deciding = false;
      auto result = compare(a, l, r);
      if (result && (lit & 1))
        result = !*result;
      return result;
    }

    std::optional<bool> compare(const Atom &a, const Sym &l, const Sym &r) {
      if (l.isConst() && r.isConst()) {
        switch (a.kind) {
        case Atom::Eq:
          return l.bits == r.bits;
        case Atom::Slt:
          return l.bits.slt(r.bits);
        case Atom::Ult:
          return l.bits.ult(r.bits);
        default:
          return std::nullopt;
        }
      }
      if (a.kind == Atom::Ult && r.isZero())
        return false;
      if (a.kind != Atom::FCmp && a.kind != Atom::Bool && loop.same(l, r))
        return a.kind == Atom::Eq;
      return std::nullopt;
    }

    Sym revisit(const Sym &s) {
      return s.isConst() ? s : evalPath(s.base, s.path);
    }

  private:
    Sym other(Value v, ArrayRef<int64_t> path) {
      Sym s;
      s.base = v;
      s.path.assign(path.begin(), path.end());
      if (auto arg = dyn_cast<BlockArgument>(v))
        if (arg.getOwner() == loop.header) {
          s.kind = Sym::Slot;
          loop.canonicalize(s);
        }
      return s;
    }

    // A vector of one element is how Triton passes scalars to loads.
    static Value lookThroughVector(Operation *def) {
      if (auto ee = dyn_cast<LLVM::ExtractElementOp>(def)) {
        auto pos = getConstInt(ee.getPosition());
        Value vec = ee.getVector();
        auto type = cast<VectorType>(vec.getType());
        // The one element of a bitcast from a scalar of the same width.
        if (auto bc = vec.getDefiningOp<LLVM::BitcastOp>())
          return type.getNumElements() == 1 && pos == 0 &&
                         bc.getArg().getType().isIntOrFloat()
                     ? bc.getArg()
                     : Value();
        while (auto ie = vec.getDefiningOp<LLVM::InsertElementOp>()) {
          auto ipos = getConstInt(ie.getPosition());
          if (!pos || !ipos)
            return Value();
          if (*pos == *ipos)
            return ie.getValue();
          vec = ie.getVector();
        }
        return Value();
      }
      if (auto bc = dyn_cast<LLVM::BitcastOp>(def)) {
        Value arg = bc.getArg();
        if (arg.getType().isIntOrFloat() && bc.getType().isIntOrFloat())
          return arg; // the bits are the same
        auto type = dyn_cast<VectorType>(arg.getType());
        if (type && type.getNumElements() == 1 && bc.getType().isIntOrFloat())
          if (auto ie = arg.getDefiningOp<LLVM::InsertElementOp>())
            return ie.getValue();
      }
      return Value();
    }

    using Key = std::pair<void *, std::vector<int64_t>>;

    Sym compute(Value v, ArrayRef<int64_t> path, const Key &key) {
      if (path.empty())
        if (auto bits = getConstBits(v))
          return Sym::constant(*bits);
      if (!path.empty() && v.getDefiningOp<LLVM::ZeroOp>())
        return other(v, path);

      Sym self = other(v, path);
      if (self.kind == Sym::Slot)
        return slot(self);
      if (loop.isInvariant(v))
        return knownFromFacts(self);

      if (auto arg = dyn_cast<BlockArgument>(v))
        return blockArgument(arg, path, self, key);

      Operation *def = v.getDefiningOp();
      if (auto a = dyn_cast<LLVM::InlineAsmOp>(def))
        return maskedLoad(a, path, self);
      if (!path.empty())
        return self;

      if (v.getType().isInteger(1)) {
        // One operand often decides, and the normal form of the other can be
        // expensive.
        bool isAnd = isa<LLVM::AndOp>(def);
        if (isAnd || isa<LLVM::OrOp>(def)) {
          Sym a = eval(def->getOperand(0));
          if (a.isConst() && a.bits.isZero() == isAnd)
            return a;
          Sym b = eval(def->getOperand(1));
          if (b.isConst() && b.bits.isZero() == isAnd)
            return b;
          if (a.isConst() || b.isConst())
            return a.isConst() ? b : a;
        }
        if (auto b = evalCondition(v))
          return Sym::constant(APInt(1, *b));
      }

      if (auto sel = dyn_cast<LLVM::SelectOp>(def)) {
        if (!sel.getCondition().getType().isInteger(1))
          return self;
        if (auto c = evalCondition(sel.getCondition()))
          return eval(*c ? sel.getTrueValue() : sel.getFalseValue());
        Sym t = eval(sel.getTrueValue()), f = eval(sel.getFalseValue());
        return loop.same(t, f) ? t : self;
      }
      if (isa<LLVM::ZExtOp, LLVM::SExtOp, LLVM::TruncOp>(def)) {
        Sym s = eval(def->getOperand(0));
        if (!s.isConst() || !v.getType().isInteger())
          return self;
        unsigned width = v.getType().getIntOrFloatBitWidth();
        return Sym::constant(isa<LLVM::SExtOp>(def)
                                 ? s.bits.sextOrTrunc(width)
                                 : s.bits.zextOrTrunc(width));
      }
      if (def->getNumOperands() == 2 && v.getType().isInteger())
        return integer(def, self);
      if (def->getNumOperands() == 2 && isa<FloatType>(v.getType()))
        return floating(def, self);
      return self;
    }

    // A slot is a constant if a false literal says so: `x != 0` is false.
    Sym slot(const Sym &self) {
      if (self.path.empty() && self.base.getType().isInteger(1))
        if (auto b = evalCondition(self.base))
          return Sym::constant(APInt(1, *b));
      return knownFromFacts(self);
    }

    Sym knownFromFacts(const Sym &self) {
      for (Literal lit : facts.falseLiterals) {
        const Atom &a = loop.atoms[lit / 2];
        bool holds = lit & 1; // the literal is false, so the atom is ...
        if (a.kind == Atom::Bool && loop.same(a.lhs, self))
          return Sym::constant(APInt(1, holds));
        if (a.kind == Atom::Eq && holds) {
          if (a.rhs.isConst() && loop.same(a.lhs, self))
            return a.rhs;
          if (a.lhs.isConst() && loop.same(a.rhs, self))
            return a.lhs;
        }
        if (a.kind == Atom::Ult && holds && a.rhs.isConst() &&
            a.rhs.bits.isOne() && loop.same(a.lhs, self))
          return Sym::constant(APInt::getZero(a.rhs.bits.getBitWidth()));
      }
      return self;
    }

    // Whether the lane does not enter the nested loop at `head`: its condition
    // is false for the values that come in.
    bool isSkipped(Block *head, const AcceptedLoop &nested) {
      if (llvm::is_contained(entering, head)) {
        ++loop.openQuestions;
        return true;
      }
      auto it = skipped->find(head);
      if (it != skipped->end())
        return it->second;
      unsigned before = loop.openQuestions;
      Evaluator ev(loop, facts);
      ev.depth = depth + 1;
      ev.skipped = skipped;
      ev.entering = entering;
      ev.entering.push_back(head); // its arguments are what comes in
      auto cond = loop.compareDnf(nested.pred, nested.redux->getOperand(0),
                                  nested.rhs, 0);
      bool result = cond && ev.isFalse(*cond);
      if (loop.openQuestions == before)
        skipped->try_emplace(head, result);
      return result;
    }

    // An argument of a block of the body. After an `if` all incoming values
    // must agree. In the header of a nested loop it is what came in if the lane
    // does not enter that loop. Or else a value that every iteration of that
    // loop leaves alone is the one that came in: assume it, and check.
    Sym blockArgument(BlockArgument arg, ArrayRef<int64_t> path,
                      const Sym &self, const Key &key) {
      // A condition on the way around the loop asks for this value again, in
      // another evaluator that does not know the guess.
      if (!loop.resolving.insert(key).second) {
        ++loop.openQuestions;
        return self;
      }
      llvm::scope_exit done([&] { loop.resolving.erase(key); });
      if (auto it = loop.accepted.find(arg.getOwner());
          it != loop.accepted.end() && isSkipped(arg.getOwner(), it->second)) {
        Value v = incoming(it->second.preheader, arg);
        return v ? evalPath(v, SmallVector<int64_t, 2>(path)) : self;
      }
      SmallVector<Value> in;
      for (Block *pred : arg.getOwner()->getPredecessors()) {
        Value v = incoming(pred, arg);
        if (!v)
          return self;
        in.push_back(v);
      }
      SmallVector<int64_t, 2> p(path.begin(), path.end());
      memo[key] = self;
      const auto before = memo;
      for (Value first : in) {
        // Nothing computed under one guess is good for the next.
        memo = before;
        Sym guess = evalPath(first, p);
        if (guess.kind != Sym::Const && guess.base == self.base &&
            guess.path == self.path)
          continue;
        memo = before;
        memo[key] = guess;
        if (llvm::all_of(in, [&](Value v) {
              return loop.same(evalPath(v, p), guess);
            }))
          return guess;
      }
      memo = before;
      return self;
    }

    Sym maskedLoad(LLVM::InlineAsmOp op, ArrayRef<int64_t> path,
                   const Sym &self) {
      auto load = matchLoadAsm(op);
      if (!load || load->maskOperand < 0 || path.size() > 1)
        return self;
      size_t k = path.empty() ? 0 : path[0];
      if (k >= load->other.size() ||
          evalCondition(op->getOperand(load->maskOperand)) !=
              std::optional<bool>(false))
        return self;
      const MaskedLoad::Other &o = load->other[k];
      if (o.operand >= 0)
        return eval(op->getOperand(o.operand));
      Type type = op->getResult(0).getType();
      if (auto st = dyn_cast<LLVM::LLVMStructType>(type))
        type = st.getBody()[k];
      if (!o.bits || !type.isIntOrFloat() ||
          type.getIntOrFloatBitWidth() != o.bits->getBitWidth())
        return self;
      return Sym::constant(*o.bits);
    }

    Sym integer(Operation *def, const Sym &self) {
      Sym a = eval(def->getOperand(0)), b = eval(def->getOperand(1));
      unsigned width = self.base.getType().getIntOrFloatBitWidth();
      auto zero = [&] { return Sym::constant(APInt::getZero(width)); };
      bool both = a.isConst() && b.isConst();
      if (isa<LLVM::AddOp>(def)) {
        if (both)
          return Sym::constant(a.bits + b.bits);
        return b.isZero() ? a : a.isZero() ? b : self;
      }
      if (isa<LLVM::SubOp>(def)) {
        if (both)
          return Sym::constant(a.bits - b.bits);
        return b.isZero() ? a : self;
      }
      if (isa<LLVM::OrOp>(def)) {
        if (both)
          return Sym::constant(a.bits | b.bits);
        if ((a.isConst() && a.bits.isAllOnes()) ||
            (b.isConst() && b.bits.isAllOnes()))
          return Sym::constant(APInt::getAllOnes(width));
        return b.isZero() ? a : a.isZero() ? b : self;
      }
      if (isa<LLVM::XOrOp>(def)) {
        if (both)
          return Sym::constant(a.bits ^ b.bits);
        return b.isZero() ? a : a.isZero() ? b : self;
      }
      if (isa<LLVM::AndOp>(def)) {
        if (both)
          return Sym::constant(a.bits & b.bits);
        return a.isZero() || b.isZero() ? zero() : self;
      }
      if (isa<LLVM::MulOp>(def)) {
        if (both)
          return Sym::constant(a.bits * b.bits);
        return a.isZero() || b.isZero() ? zero() : self;
      }
      if (isa<LLVM::ShlOp, LLVM::LShrOp, LLVM::AShrOp>(def)) {
        if (both && b.bits.ult(width))
          return Sym::constant(isa<LLVM::ShlOp>(def)    ? a.bits.shl(b.bits)
                               : isa<LLVM::LShrOp>(def) ? a.bits.lshr(b.bits)
                                                        : a.bits.ashr(b.bits));
        return b.isZero() ? a : self;
      }
      if (isa<LLVM::SMaxOp, LLVM::SMinOp, LLVM::UMaxOp, LLVM::UMinOp>(def))
        return loop.same(a, b) ? a : self;
      return self;
    }

    // Only what holds bit for bit. `x + 0.0` is x unless x is -0.0.
    Sym floating(Operation *def, const Sym &self) {
      if (!isa<LLVM::FAddOp, LLVM::FSubOp, LLVM::FMulOp>(def))
        return self;
      Sym a = eval(def->getOperand(0)), b = eval(def->getOperand(1));
      const auto &sem = cast<FloatType>(self.base.getType()).getFloatSemantics();
      if (a.isConst() && b.isConst()) {
        APFloat x(sem, a.bits), y(sem, b.bits);
        if (x.isNaN() || y.isNaN())
          return self;
        auto nearest = APFloat::rmNearestTiesToEven;
        if (isa<LLVM::FAddOp>(def))
          x.add(y, nearest);
        else if (isa<LLVM::FSubOp>(def))
          x.subtract(y, nearest);
        else
          x.multiply(y, nearest);
        return x.isNaN() ? self : Sym::constant(x.bitcastToAPInt());
      }
      if (isa<LLVM::FAddOp>(def)) {
        if (b.isZero() && loop.isResultOfAddition(a))
          return a;
        if (a.isZero() && loop.isResultOfAddition(b))
          return b;
      }
      return self;
    }

    LoopAnalysis &loop;
    Facts facts;
    std::map<Key, Sym> memo;
    std::shared_ptr<std::map<Block *, bool>> skipped =
        std::make_shared<std::map<Block *, bool>>();
    SmallVector<Block *, 4> entering;
    int depth = 0;
    bool deciding = false;
  };

  // A counter that is the same in all elements of a tile is carried once per
  // element, and computed once: the fields of its struct start equal and get
  // the same value on every back edge. Use one name for them.
  void findEqualSlots() {
    for (BlockArgument arg : header->getArguments()) {
      auto st = dyn_cast<LLVM::LLVMStructType>(arg.getType());
      if (!st)
        continue;
      auto fields = [&](Value in, int64_t i, int64_t j) {
        Evaluator ev(*this, Facts{});
        return in && same(ev.evalPath(in, {i}), ev.evalPath(in, {j}));
      };
      SmallVector<int64_t> name(llvm::to_vector(
          llvm::seq<int64_t>(0, st.getBody().size())));
      for (int64_t i : llvm::seq<int64_t>(1, name.size()))
        for (int64_t j : llvm::seq<int64_t>(0, i))
          if (name[j] == j && st.getBody()[i] == st.getBody()[j] &&
              fields(incoming(preheader, arg), i, j) &&
              llvm::all_of(latchPreds, [&](Block *pred) {
                return fields(incoming(pred, arg), i, j);
              })) {
            name[i] = j;
            break;
          }
      slotNames[arg.getArgNumber()] = name;
    }
  }

  void canonicalize(Sym &s) {
    auto it = slotNames.find(cast<BlockArgument>(s.base).getArgNumber());
    if (it != slotNames.end() && s.path.size() == 1)
      s.path[0] = it->second[s.path[0]];
  }

  // The slot holds a constant other than -0.0 and NaN at first, and the result
  // of an addition later. Adding +0.0 to such a value gives the same bits: a
  // sum is -0.0 only if both terms are, and a NaN that comes out of an
  // addition has the one bit pattern the hardware uses.
  bool isResultOfAddition(const Sym &s) {
    if (s.kind != Sym::Slot || checkingAddition)
      return false;
    llvm::SaveAndRestore<bool> guard(checkingAddition, true);
    auto arg = cast<BlockArgument>(s.base);
    auto start = initial(s);
    if (!start || !start->isConst())
      return false;
    Type type = arg.getType();
    for (int64_t i : s.path) {
      auto st = dyn_cast<LLVM::LLVMStructType>(type);
      if (!st)
        return false;
      type = st.getBody()[i];
    }
    auto floatType = dyn_cast<FloatType>(type);
    if (!floatType)
      return false;
    APFloat x(floatType.getFloatSemantics(), start->bits);
    if (x.isNaN() || x.isNegZero())
      return false;
    return llvm::all_of(latchPreds, [&](Block *pred) {
      Value in = incoming(pred, arg);
      if (!in)
        return false;
      Sym next = Evaluator(*this, Facts{}).evalPath(in, s.path);
      return isAddition(next, s, 0);
    });
  }

  bool isAddition(const Sym &v, const Sym &slot, int depth) {
    if (same(v, slot))
      return true;
    if (v.kind != Sym::Other || !v.path.empty() || depth > 8)
      return false;
    Operation *def = v.base.getDefiningOp();
    if (!def)
      return false;
    if (auto sel = dyn_cast<LLVM::SelectOp>(def))
      return isAddition(plain(sel.getTrueValue()), slot, depth + 1) &&
             isAddition(plain(sel.getFalseValue()), slot, depth + 1);
    if (auto add = dyn_cast<LLVM::FAddOp>(def))
      return isAddition(plain(add.getLhs()), slot, depth + 1) ||
             isAddition(plain(add.getRhs()), slot, depth + 1);
    return false;
  }

  // What the preheader passes for a slot.
  std::optional<Sym> initial(const Sym &s) {
    Value in = incoming(preheader, cast<BlockArgument>(s.base));
    if (!in)
      return std::nullopt;
    return Evaluator(*this, Facts{}).evalPath(in, s.path);
  }

  //===--- conditions -----------------------------------------------------===//

  Literal intern(Atom a, bool negated) {
    for (auto [i, b] : llvm::enumerate(atoms))
      if (a.kind == b.kind && a.fpred == b.fpred && same(a.lhs, b.lhs) &&
          (a.kind == Atom::Bool || same(a.rhs, b.rhs)))
        return 2 * i + negated;
    atoms.push_back(std::move(a));
    return 2 * (atoms.size() - 1) + negated;
  }

  static Dnf boolean(bool b) { return b ? Dnf{Conjunction{}} : Dnf{}; }

  static std::optional<Dnf> disjoin(std::optional<Dnf> a,
                                    std::optional<Dnf> b) {
    if (!a || !b || a->size() + b->size() > kMaxConjunctions)
      return std::nullopt;
    for (Conjunction &c : *b)
      if (!llvm::is_contained(*a, c))
        a->push_back(std::move(c));
    return a;
  }

  static std::optional<Dnf> conjoin(const std::optional<Dnf> &a,
                                    const std::optional<Dnf> &b) {
    if (!a || !b || a->size() * b->size() > kMaxConjunctions)
      return std::nullopt;
    Dnf out;
    for (const Conjunction &x : *a)
      for (const Conjunction &y : *b) {
        Conjunction c(x);
        c.append(y.begin(), y.end());
        llvm::sort(c);
        c.erase(llvm::unique(c), c.end());
        if (c.size() > kMaxLiterals)
          return std::nullopt;
        bool contradiction = false;
        for (size_t i = 1; i < c.size(); ++i)
          contradiction |= (c[i] ^ 1) == c[i - 1];
        if (!contradiction && !llvm::is_contained(out, c))
          out.push_back(std::move(c));
      }
    return out;
  }

  std::optional<Dnf> literal(Atom a, bool negated) {
    return Dnf{Conjunction{intern(std::move(a), negated)}};
  }

  // Disjunctive normal form of a value of type i1, or of its negation.
  std::optional<Dnf> dnf(Value v, bool negated, int depth) {
    if (depth > kMaxDepth)
      return std::nullopt;
    if (auto c = getConstBits(v))
      return boolean(!c->isZero() != negated);
    auto both = [&](Value a, Value b, bool isAnd) {
      auto x = dnf(a, negated, depth + 1), y = dnf(b, negated, depth + 1);
      return isAnd != negated ? conjoin(x, y) : disjoin(x, y);
    };
    Operation *def = v.getDefiningOp();
    if (auto op = dyn_cast_or_null<LLVM::AndOp>(def))
      return both(op.getLhs(), op.getRhs(), true);
    if (auto op = dyn_cast_or_null<LLVM::OrOp>(def))
      return both(op.getLhs(), op.getRhs(), false);
    if (auto op = dyn_cast_or_null<LLVM::XOrOp>(def)) {
      for (auto [a, b] : {std::pair(op.getLhs(), op.getRhs()),
                          std::pair(op.getRhs(), op.getLhs())})
        if (auto c = getConstBits(b))
          return dnf(a, negated != !c->isZero(), depth + 1);
    }
    if (auto op = dyn_cast_or_null<LLVM::SelectOp>(def)) {
      if (op.getCondition().getType().isInteger(1)) {
        Value c = op.getCondition();
        return disjoin(conjoin(dnf(c, false, depth + 1),
                               dnf(op.getTrueValue(), negated, depth + 1)),
                       conjoin(dnf(c, true, depth + 1),
                               dnf(op.getFalseValue(), negated, depth + 1)));
      }
    }
    if (auto op = dyn_cast_or_null<LLVM::ICmpOp>(def)) {
      if (op.getLhs().getType().isInteger()) {
        auto pred = op.getPredicate();
        if (negated)
          pred = invert(pred);
        if (auto c = getConstBits(op.getRhs()))
          return compareDnf(pred, op.getLhs(), *c, depth + 1);
        if (auto c = getConstBits(op.getLhs()))
          return compareDnf(swap(pred), op.getRhs(), *c, depth + 1);
        return compareLiteral(pred, plain(op.getLhs()), plain(op.getRhs()));
      }
    }
    if (auto op = dyn_cast_or_null<LLVM::FCmpOp>(def))
      return literal({Atom::FCmp, op.getPredicate(), plain(op.getLhs()),
                      plain(op.getRhs())},
                     negated);
    // Through structs and block arguments.
    Sym s = plainNoCondition(v);
    if (s.isConst())
      return boolean(!s.bits.isZero() != negated);
    if (s.path.empty() && s.base != v)
      return dnf(s.base, negated, depth + 1);
    return literal({Atom::Bool, LLVM::FCmpPredicate::_false, s, Sym()},
                   negated);
  }

  // Resolves an i1 through structs and block arguments without asking for its
  // disjunctive normal form, which would come back here.
  Sym plainNoCondition(Value v) {
    SmallVector<int64_t, 2> path;
    while (Operation *def = v.getDefiningOp()) {
      if (auto ev = dyn_cast<LLVM::ExtractValueOp>(def)) {
        path.insert(path.begin(), ev.getPosition().begin(),
                    ev.getPosition().end());
        v = ev.getContainer();
        continue;
      }
      auto iv = dyn_cast<LLVM::InsertValueOp>(def);
      if (!iv)
        break;
      ArrayRef<int64_t> pos = iv.getPosition();
      if (pos == ArrayRef(path)) {
        v = iv.getValue();
        path.clear();
      } else if (pos.size() == path.size()) {
        v = iv.getContainer();
      } else {
        break;
      }
    }
    Sym s;
    s.base = v;
    s.path = path;
    if (auto arg = dyn_cast<BlockArgument>(v))
      if (arg.getOwner() == header) {
        s.kind = Sym::Slot;
        canonicalize(s);
      }
    if (path.empty())
      if (auto bits = getConstBits(v))
        return Sym::constant(*bits);
    return s;
  }

  static LLVM::ICmpPredicate invert(LLVM::ICmpPredicate p) {
    using P = LLVM::ICmpPredicate;
    switch (p) {
    case P::eq: return P::ne;
    case P::ne: return P::eq;
    case P::slt: return P::sge;
    case P::sle: return P::sgt;
    case P::sgt: return P::sle;
    case P::sge: return P::slt;
    case P::ult: return P::uge;
    case P::ule: return P::ugt;
    case P::ugt: return P::ule;
    case P::uge: return P::ult;
    }
    llvm_unreachable("unknown predicate");
  }

  static LLVM::ICmpPredicate swap(LLVM::ICmpPredicate p) {
    using P = LLVM::ICmpPredicate;
    switch (p) {
    case P::slt: return P::sgt;
    case P::sle: return P::sge;
    case P::sgt: return P::slt;
    case P::sge: return P::sle;
    case P::ult: return P::ugt;
    case P::ule: return P::uge;
    case P::ugt: return P::ult;
    case P::uge: return P::ule;
    default: return p;
    }
  }

  // One way to write each comparison: `==` and `<` and their negations, with a
  // constant on the right.
  std::optional<Dnf> compareLiteral(LLVM::ICmpPredicate p, Sym l, Sym r) {
    using P = LLVM::ICmpPredicate;
    if (l.isConst() && r.isConst())
      return boolean(holds(p, l.bits, r.bits));
    if (l.isConst()) {
      std::swap(l, r);
      p = swap(p);
    }
    auto none = LLVM::FCmpPredicate::_false;
    if (p == P::eq || p == P::ne)
      return literal({Atom::Eq, none, l, r}, p == P::ne);
    bool isSigned = p == P::slt || p == P::sle || p == P::sgt || p == P::sge;
    auto kind = isSigned ? Atom::Slt : Atom::Ult;
    bool less = p == P::slt || p == P::ult, lessEq = p == P::sle || p == P::ule;
    bool greater = p == P::sgt || p == P::ugt;
    if (r.isConst()) {
      if (lessEq || greater) { // x <= c is x < c + 1, x > c is not that
        if (isSigned ? r.bits.isMaxSignedValue() : r.bits.isMaxValue())
          return boolean(lessEq);
        r.bits += 1;
      }
      return literal({kind, none, l, r}, !(less || lessEq));
    }
    if (less || !(lessEq || greater)) // <, >=
      return literal({kind, none, l, r}, !less);
    return literal({kind, none, r, l}, lessEq); // l <= r is not r < l
  }

  // The value is 0 or more, whatever the lane does.
  bool isNonNegative(Value v, int depth = 0) {
    if (auto c = getConstBits(v))
      return !c->isNegative();
    Operation *def = v.getDefiningOp();
    if (!def || depth > 8)
      return false;
    if (isa<LLVM::ZExtOp>(def))
      return true;
    if (auto sel = dyn_cast<LLVM::SelectOp>(def))
      return isNonNegative(sel.getTrueValue(), depth + 1) &&
             isNonNegative(sel.getFalseValue(), depth + 1);
    if (isa<LLVM::SMaxOp, LLVM::SMinOp, LLVM::UMaxOp, LLVM::UMinOp, LLVM::OrOp>(
            def))
      return isNonNegative(def->getOperand(0), depth + 1) &&
             isNonNegative(def->getOperand(1), depth + 1);
    if (isa<LLVM::AndOp>(def))
      return isNonNegative(def->getOperand(0), depth + 1) ||
             isNonNegative(def->getOperand(1), depth + 1);
    return false;
  }

  // `z p c`, taking apart the ways a mask becomes an integer and the maximum
  // over the elements that a lane has of a tile.
  std::optional<Dnf> compareDnf(LLVM::ICmpPredicate p, Value z, const APInt &c,
                                int depth) {
    using P = LLVM::ICmpPredicate;
    if (depth > kMaxDepth)
      return std::nullopt;
    if (auto k = getConstBits(z))
      return boolean(holds(p, *k, c));
    Operation *def = z.getDefiningOp();
    if (!def)
      return compareLiteral(p, plain(z), Sym::constant(c));

    // On values that are not negative, `x != 0` is `x > 0` and `x == 0` is
    // `x < 1`, signed or not.
    bool nonZero = c.isZero() && (p == P::ne || p == P::ugt || p == P::sgt);
    bool isZero = c.isZero() && (p == P::eq || p == P::ule || p == P::sle);
    if (c.isOne()) {
      nonZero |= p == P::sge || p == P::uge;
      isZero |= p == P::slt || p == P::ult;
    }

    if (isa<LLVM::ZExtOp, LLVM::SExtOp>(def) &&
        def->getOperand(0).getType().isInteger(1)) {
      unsigned w = c.getBitWidth();
      APInt one = isa<LLVM::ZExtOp>(def) ? APInt(w, 1) : APInt::getAllOnes(w);
      bool whenTrue = holds(p, one, c), whenFalse = holds(p, APInt(w, 0), c);
      if (whenTrue == whenFalse)
        return boolean(whenTrue);
      return dnf(def->getOperand(0), whenFalse, depth + 1);
    }
    if (auto sel = dyn_cast<LLVM::SelectOp>(def)) {
      if (sel.getCondition().getType().isInteger(1)) {
        Value cond = sel.getCondition();
        return disjoin(
            conjoin(dnf(cond, false, depth + 1),
                    compareDnf(p, sel.getTrueValue(), c, depth + 1)),
            conjoin(dnf(cond, true, depth + 1),
                    compareDnf(p, sel.getFalseValue(), c, depth + 1)));
      }
    }
    auto split = [&](bool isAnd) {
      auto x = compareDnf(p, def->getOperand(0), c, depth + 1);
      auto y = compareDnf(p, def->getOperand(1), c, depth + 1);
      return isAnd ? conjoin(x, y) : disjoin(x, y);
    };
    bool sMore = p == P::sgt || p == P::sge, sLess = p == P::slt || p == P::sle;
    bool uMore = p == P::ugt || p == P::uge, uLess = p == P::ult || p == P::ule;
    bool nonNegative = (nonZero || isZero) && isNonNegative(z);
    if (isa<LLVM::SMaxOp>(def)) {
      if (sMore || (nonZero && nonNegative))
        return split(false);
      if (sLess || (isZero && nonNegative))
        return split(true);
    }
    if (isa<LLVM::SMinOp>(def)) {
      if (sMore || (nonZero && nonNegative))
        return split(true);
      if (sLess || (isZero && nonNegative))
        return split(false);
    }
    if (isa<LLVM::UMaxOp>(def)) {
      if (uMore || (nonZero && (p == P::ne || nonNegative)))
        return split(false);
      if (uLess || (isZero && (p == P::eq || nonNegative)))
        return split(true);
    }
    if (isa<LLVM::UMinOp>(def)) {
      if (uMore || (nonZero && (p == P::ne || nonNegative)))
        return split(true);
      if (uLess || (isZero && (p == P::eq || nonNegative)))
        return split(false);
    }
    if (isa<LLVM::OrOp>(def)) {
      if (nonZero && (p == P::ne || p == P::ugt || p == P::uge || nonNegative))
        return split(false);
      if (isZero && (p == P::eq || p == P::ule || p == P::ult || nonNegative))
        return split(true);
    }
    // A sum of masks: how `tl.sum(mask)` starts on a tile of 64.
    if (auto add = dyn_cast<LLVM::AddOp>(def))
      if ((nonZero || isZero) && isSmallCount(z, 0))
        return split(isZero);
    return compareLiteral(p, plain(z), Sym::constant(c));
  }

public:
  static bool holds(LLVM::ICmpPredicate p, const APInt &a, const APInt &b) {
    using P = LLVM::ICmpPredicate;
    switch (p) {
    case P::eq: return a == b;
    case P::ne: return a != b;
    case P::slt: return a.slt(b);
    case P::sle: return a.sle(b);
    case P::sgt: return a.sgt(b);
    case P::sge: return a.sge(b);
    case P::ult: return a.ult(b);
    case P::ule: return a.ule(b);
    case P::ugt: return a.ugt(b);
    case P::uge: return a.uge(b);
    }
    llvm_unreachable("unknown predicate");
  }

  // The sum of a few zero-extended bits. It is zero only if they all are, and
  // neither it nor its sum over 32 lanes overflows.
  static bool isSmallCount(Value v, int depth) {
    if (v.getType().getIntOrFloatBitWidth() < 16)
      return false;
    Operation *def = v.getDefiningOp();
    if (!def || depth > 8)
      return false;
    if (isa<LLVM::ZExtOp>(def))
      return def->getOperand(0).getType().isInteger(1);
    if (auto sel = dyn_cast<LLVM::SelectOp>(def)) {
      auto t = getConstInt(sel.getTrueValue()), f = getConstInt(sel.getFalseValue());
      return t && f && *t >= 0 && *t <= 1 && *f >= 0 && *f <= 1;
    }
    if (isa<LLVM::AddOp>(def))
      return isSmallCount(def->getOperand(0), depth + 1) &&
             isSmallCount(def->getOperand(1), depth + 1);
    return false;
  }

  // Every element is 0 or 1.
  static bool isMask(Value v, int depth = 0) {
    if (auto c = getConstBits(v))
      return c->ule(1);
    Operation *def = v.getDefiningOp();
    if (!def || depth > 8)
      return false;
    if (isa<LLVM::ZExtOp>(def))
      return def->getOperand(0).getType().isInteger(1);
    if (isa<LLVM::SelectOp>(def))
      return isMask(def->getOperand(1), depth + 1) &&
             isMask(def->getOperand(2), depth + 1);
    if (isa<LLVM::SMaxOp, LLVM::SMinOp, LLVM::UMaxOp, LLVM::UMinOp, LLVM::OrOp,
            LLVM::AndOp>(def))
      return isMask(def->getOperand(0), depth + 1) &&
             isMask(def->getOperand(1), depth + 1);
    return false;
  }

private:
  //===--- (4) and (5) ----------------------------------------------------===//

  Facts inactive(std::optional<Literal> alsoFalse = std::nullopt) {
    Facts f;
    f.laneInactive = true;
    for (const Conjunction &c : laneCond)
      if (c.size() == 1)
        f.falseLiterals.push_back(c.front());
    if (alsoFalse && !llvm::is_contained(f.falseLiterals, *alsoFalse))
      f.falseLiterals.push_back(*alsoFalse);
    return f;
  }

  // The value that slot `s` has in the next iteration, on every back edge.
  template <typename Fn>
  bool onEveryBackEdge(const Sym &s, const Facts &facts, Fn check) {
    auto arg = cast<BlockArgument>(s.base);
    return llvm::all_of(latchPreds, [&](Block *pred) {
      Value in = incoming(pred, arg);
      if (!in)
        return false;
      Evaluator ev(*this, facts);
      return check(ev, in);
    });
  }

  // `s`, read at the top of the loop, is the same in the next iteration.
  bool isUnchanged(const Sym &s, const Facts &facts, int depth = 0) {
    if (s.isConst())
      return true;
    if (s.kind == Sym::Slot) {
      if (!isScalar(s))
        return false;
      return onEveryBackEdge(s, facts, [&](Evaluator &ev, Value in) {
        Sym next = ev.evalPath(in, s.path);
        return same(next, s) || same(next, ev.revisit(s));
      });
    }
    if (isInvariant(s.base))
      return true;
    Operation *def = s.base.getDefiningOp();
    if (!def || depth > 8 || !(isPureOp(def) || isPlainLoad(def)))
      return false;
    return llvm::all_of(def->getOperands(), [&](Value v) {
      return isUnchanged(plain(v), facts, depth + 1);
    });
  }

  static bool isScalar(const Sym &s) {
    Type type = s.base.getType();
    for (int64_t i : s.path) {
      auto st = dyn_cast<LLVM::LLVMStructType>(type);
      if (!st || i >= (int64_t)st.getBody().size())
        return false;
      type = st.getBody()[i];
    }
    return !isa<LLVM::LLVMStructType, LLVM::LLVMArrayType>(type);
  }

  // Sign of an amount added to a counter: it is small, and the same in every
  // case.
  Direction stepOf(Evaluator &ev, Value v, int depth = 0) {
    Sym s = ev.eval(v);
    if (s.isConst()) {
      if (s.bits.getBitWidth() > 64)
        return Direction::Unknown;
      int64_t c = s.bits.getSExtValue();
      if (c > kMaxStep || c < -kMaxStep)
        return Direction::Unknown;
      return c == 0 ? Direction::Same : c > 0 ? Direction::Up : Direction::Down;
    }
    Operation *def = v.getDefiningOp();
    if (!def || depth > 8)
      return Direction::Unknown;
    if (isa<LLVM::ZExtOp>(def) && def->getOperand(0).getType().isInteger(1))
      return Direction::Up;
    if (auto sel = dyn_cast<LLVM::SelectOp>(def))
      return join(stepOf(ev, sel.getTrueValue(), depth + 1),
                  stepOf(ev, sel.getFalseValue(), depth + 1));
    return Direction::Unknown;
  }

  // How `v`, computed on the back edge, compares with slot `s`.
  Direction moveOf(Evaluator &ev, Value v, SmallVector<int64_t, 2> path,
                   const Sym &s, int depth = 0) {
    Sym next = ev.evalPath(v, path);
    if (same(next, s))
      return Direction::Same;
    if (next.kind != Sym::Other || !next.path.empty() || depth > 8)
      return Direction::Unknown;
    Operation *def = next.base.getDefiningOp();
    if (!def)
      return Direction::Unknown;
    if (auto add = dyn_cast<LLVM::AddOp>(def)) {
      for (auto [a, b] : {std::pair(add.getLhs(), add.getRhs()),
                          std::pair(add.getRhs(), add.getLhs())}) {
        Direction d = moveOf(ev, a, {}, s, depth + 1);
        if (d != Direction::Unknown)
          return join(d, stepOf(ev, b));
      }
      return Direction::Unknown;
    }
    if (auto sub = dyn_cast<LLVM::SubOp>(def))
      return join(moveOf(ev, sub.getLhs(), {}, s, depth + 1),
                  flip(stepOf(ev, sub.getRhs())));
    if (auto sel = dyn_cast<LLVM::SelectOp>(def))
      return join(moveOf(ev, sel.getTrueValue(), {}, s, depth + 1),
                  moveOf(ev, sel.getFalseValue(), {}, s, depth + 1));
    return Direction::Unknown;
  }

  // How an operand of a comparison moves from one iteration to the next.
  Direction directionOf(const Sym &s, const Facts &facts, int depth = 0) {
    if (isUnchanged(s, facts))
      return Direction::Same;
    if (s.isConst() || depth > 8)
      return Direction::Unknown;
    if (s.kind == Sym::Slot) {
      Direction all = Direction::Same;
      if (!onEveryBackEdge(s, facts, [&](Evaluator &ev, Value in) {
            all = join(all, moveOf(ev, in, s.path, s));
            return all != Direction::Unknown;
          }))
        return Direction::Unknown;
      return all;
    }
    Operation *def = s.base.getDefiningOp();
    if (!def || !s.path.empty())
      return Direction::Unknown;
    auto of = [&](unsigned i) {
      return directionOf(plain(def->getOperand(i)), facts, depth + 1);
    };
    if (isa<LLVM::AddOp>(def))
      return join(of(0), of(1));
    if (isa<LLVM::SubOp>(def))
      return join(of(0), flip(of(1)));
    if (isa<LLVM::SExtOp>(def))
      return of(0);
    return Direction::Unknown;
  }

  // (5) for one comparison: false now, with L, means false in the next
  // iteration.
  bool staysFalse(Literal lit) {
    const Atom a = atoms[lit / 2];
    const bool negated = lit & 1;
    Facts facts = inactive(lit);

    if (a.kind == Atom::Bool) {
      if (isUnchanged(a.lhs, facts))
        return true;
      if (a.lhs.kind != Sym::Slot)
        return false;
      return onEveryBackEdge(a.lhs, facts, [&](Evaluator &ev, Value in) {
        Sym next = ev.evalPath(in, a.lhs.path);
        return next.isConst() && next.bits.isZero() != negated;
      });
    }

    if (isUnchanged(a.lhs, facts) && isUnchanged(a.rhs, facts))
      return true;
    if (a.kind == Atom::FCmp)
      return false;

    // The next operands are known, and decide it.
    if (a.lhs.kind == Sym::Slot && a.rhs.isConst() &&
        onEveryBackEdge(a.lhs, facts, [&](Evaluator &ev, Value in) {
          auto next = ev.compare(a, ev.evalPath(in, a.lhs.path), a.rhs);
          return next && *next == negated;
        }))
      return true;
    if (a.kind == Atom::Eq)
      return false;

    Direction l = directionOf(a.lhs, facts), r = directionOf(a.rhs, facts);
    if (l == Direction::Unknown || r == Direction::Unknown)
      return false;
    // `l < r` is false: l may grow and r may shrink. Negated, the other way.
    if (negated)
      std::swap(l, r);
    if (l == Direction::Down || r == Direction::Up)
      return false;
    // An unsigned counter that goes down passes zero and starts again from
    // the largest value.
    return a.kind != Atom::Ult || r != Direction::Down;
  }

  // (4)
  bool checkLiveOuts() {
    const Facts facts = inactive();
    auto usedOutside = [&](Value v) {
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (!inLoop.contains(user->getBlock()))
          return true;
        // What the latch passes to the exit is read there.
        if (user == latch &&
            llvm::is_contained(latch.getFalseDestOperands(), v))
          return true;
      }
      return false;
    };
    auto frozen = [&](Value v, SmallVector<int64_t, 2> path) {
      return isUnchanged(Evaluator(*this, Facts{}).evalPath(v, path), facts);
    };
    const StringRef reason =
        "a value read after the loop changes while its lane is inactive";
    for (BlockArgument arg : header->getArguments()) {
      SmallVector<SmallVector<int64_t, 2>> paths;
      bool whole = false;
      for (Operation *user : arg.getUsers()) {
        bool inside = inLoop.contains(user->getBlock());
        auto ev = dyn_cast<LLVM::ExtractValueOp>(user);
        if (!inside && ev)
          paths.emplace_back(ev.getPosition());
        else if (!inside || (user == latch && usedOutside(arg)))
          whole = true;
      }
      if (whole) {
        auto st = dyn_cast<LLVM::LLVMStructType>(arg.getType());
        if (st)
          for (int64_t i = 0, e = st.getBody().size(); i < e; ++i)
            paths.push_back({i});
        else
          paths.push_back({});
      }
      if (paths.empty())
        continue;
      ++liveOuts;
      for (auto &path : paths)
        if (!frozen(arg, path))
          return fail(reason);
    }
    // CSE makes the code after the loop reuse what the header computed.
    for (Block *b : inLoop)
      for (Operation &op : *b)
        for (Value v : op.getResults())
          if (usedOutside(v) && (b != header || !frozen(v, {})))
            return fail(reason);
    return true;
  }

  LLVM::CondBrOp latch;
  const AcceptedLoops &accepted;
  Block *header = nullptr;
  Block *exitBlk = nullptr;
  Block *preheader = nullptr;
  SmallVector<Block *, 8> bodyBlocks;
  SmallVector<Block *, 4> latchPreds;
  llvm::SmallPtrSet<Block *, 8> inLoop;
  std::map<unsigned, SmallVector<int64_t>> slotNames;
  std::vector<Atom> atoms;
  Dnf laneCond;
  unsigned liveOuts = 0;
  bool checkingAddition = false;
  std::set<std::pair<void *, std::vector<int64_t>>> resolving;
  DenseMap<Value, Sym> plainValues;
  unsigned openQuestions = 0;
  unsigned steps = 0;
  StringRef why;
};

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

// A latch on "some lane satisfies `input pred rhs`".
struct Latch {
  LLVM::CondBrOp branch;
  LLVM::ICmpOp anyCmp;
  NVVM::ReduxOp redux;
  LLVM::ICmpPredicate pred;
  APInt rhs{32, 0};
};

// (1)
static std::optional<Latch> matchLatch(LLVM::CondBrOp branch) {
  using P = LLVM::ICmpPredicate;
  using K = NVVM::ReductionKind;
  auto cmp = branch.getCondition().getDefiningOp<LLVM::ICmpOp>();
  if (!cmp || !cmp->hasOneUse())
    return std::nullopt;
  auto redux = cmp.getLhs().getDefiningOp<NVVM::ReduxOp>();
  auto rhs = getConstBits(cmp.getRhs());
  if (!redux || !redux->hasOneUse() || !rhs ||
      redux->getBlock() != branch->getBlock() || redux.getAbs() ||
      redux.getNan() || !redux.getVal().getType().isInteger())
    return std::nullopt;
  // A partial mask means that the lanes are already known to be apart.
  auto mask = getConstInt(redux.getMaskAndClamp());
  if (!mask || (*mask != -1 && *mask != 0xffffffff))
    return std::nullopt;

  Latch latch{branch, cmp, redux, cmp.getPredicate(), *rhs};
  Value z = redux.getVal();
  P p = cmp.getPredicate();
  K kind = redux.getKind();
  bool isMask = LoopAnalysis::isMask(z);

  // `max(z) > c` is "some z > c", and so on.
  if (kind == K::MAX && (p == P::sgt || p == P::sge))
    return latch;
  if (kind == K::UMAX && (p == P::ugt || p == P::uge))
    return latch;
  if (kind == K::MIN && (p == P::slt || p == P::sle))
    return latch;
  if (kind == K::UMIN && (p == P::ult || p == P::ule))
    return latch;
  if ((kind == K::UMAX || kind == K::OR) && p == P::ne && rhs->isZero())
    return latch;
  if (kind == K::UMIN && p == P::eq && rhs->isZero())
    return latch;

  // On masks, 0 or 1 in every lane, the other ways to say it.
  bool count = kind == K::ADD && LoopAnalysis::isSmallCount(z, 0);
  bool isZero = rhs->isZero(), isOne = rhs->isOne();
  bool some = (isZero && (p == P::ne || p == P::sgt || p == P::ugt)) ||
              (isOne && (p == P::sge || p == P::uge));
  bool someNot = (isZero && (p == P::eq || p == P::sle || p == P::ule)) ||
                 (isOne && (p == P::slt || p == P::ult || p == P::ne));
  latch.rhs = APInt::getZero(rhs->getBitWidth());
  bool isMax = kind == K::MAX || kind == K::UMAX || kind == K::OR;
  bool isMin = kind == K::MIN || kind == K::UMIN || kind == K::AND;
  if ((isMask && isMax && (some || (isOne && p == P::eq))) || (count && some)) {
    latch.pred = P::ne;
    return latch;
  }
  if (isMask && isMin && someNot) {
    latch.pred = P::eq;
    return latch;
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Shuffles of a value that all lanes share
//===----------------------------------------------------------------------===//

// With two elements per lane and aligned pointers Triton loads and stores the
// pairs as vectors, and keeps the counter of the loop in another layout. It
// then converts it with `nvvm.shfl.sync` in every iteration, although a
// counter that starts at a constant and moves by a constant is the same in all
// lanes. Such a shuffle gives each lane what it already has.
//
// This runs before any loop is rewritten, when the lanes take every latch in
// `loops` together: an argument of such a header is the same in all lanes if
// what enters it from both edges is. While that is being decided it is assumed,
// as in any induction.
class SharedValues {
public:
  using Loops = DenseMap<Block *, std::pair<Block *, Block *>>; // by header
  explicit SharedValues(const Loops &loops) : loops(loops) {}

  bool isShared(Value v) {
    steps = 0;
    assumedShared.clear();
    assumedEqual.clear();
    return shared(v);
  }

private:
  static constexpr unsigned kMaxSteps = 2000;
  using Slot = std::pair<Value, int64_t>; // an argument, and a field or -1

  // The argument, or field of a struct-typed argument, that `v` reads.
  // Looks through the structs that are built on the way.
  static Value look(Value v) {
    while (auto get = v.getDefiningOp<LLVM::ExtractValueOp>()) {
      if (get.getPosition().size() != 1)
        return v;
      Value field = fieldOf(get.getContainer(), get.getPosition()[0]);
      if (!field)
        return v;
      v = field;
    }
    return v;
  }
  static Value fieldOf(Value s, int64_t i) {
    while (auto put = s.getDefiningOp<LLVM::InsertValueOp>()) {
      if (put.getPosition().size() != 1)
        return {};
      if (put.getPosition()[0] == i)
        return put.getValue();
      s = put.getContainer();
    }
    return {};
  }
  std::optional<Slot> slotOf(Value v) const {
    int64_t field = -1;
    if (auto get = v.getDefiningOp<LLVM::ExtractValueOp>()) {
      if (get.getPosition().size() != 1)
        return std::nullopt;
      field = get.getPosition()[0];
      v = get.getContainer();
    }
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || !loops.contains(arg.getOwner()))
      return std::nullopt;
    return Slot(v, field);
  }
  // What enters the slot from `pred`.
  static Value incoming(Slot slot, Block *pred) {
    auto arg = cast<BlockArgument>(slot.first);
    auto branch = cast<BranchOpInterface>(pred->getTerminator());
    for (unsigned i = 0, e = pred->getNumSuccessors(); i != e; ++i)
      if (pred->getSuccessor(i) == arg.getOwner()) {
        Value v = branch.getSuccessorOperands(i)[arg.getArgNumber()];
        return !v || slot.second < 0 ? v : fieldOf(v, slot.second);
      }
    return {};
  }

  bool shared(Value v) {
    v = look(v);
    if (++steps > kMaxSteps)
      return false;
    if (auto slot = slotOf(v)) {
      if (llvm::is_contained(assumedShared, *slot))
        return true;
      assumedShared.push_back(*slot);
      auto [entry, back] = loops.lookup(
          cast<BlockArgument>(slot->first).getOwner());
      Value a = incoming(*slot, entry), b = incoming(*slot, back);
      bool ok = a && b && shared(a) && shared(b);
      assumedShared.pop_back();
      return ok;
    }
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto func = dyn_cast<LLVM::LLVMFuncOp>(arg.getOwner()->getParentOp());
      return func && arg.getOwner()->isEntryBlock() &&
             func->hasAttr(NVVM::NVVMDialect::getKernelFuncAttrName());
    }
    Operation *def = v.getDefiningOp();
    if (!isPureOp(def) ||
        isa<LLVM::UndefOp, LLVM::PoisonOp, LLVM::FreezeOp>(def))
      return false;
    if (auto select = dyn_cast<LLVM::SelectOp>(def))
      if (equal(select.getTrueValue(), select.getFalseValue()))
        return shared(select.getTrueValue());
    return llvm::all_of(def->getOperands(), [&](Value o) { return shared(o); });
  }

  // `a` and `b` are the same value, in every iteration.
  bool equal(Value a, Value b) {
    a = look(a);
    b = look(b);
    if (a == b)
      return true;
    if (++steps > kMaxSteps || a.getType() != b.getType())
      return false;
    auto x = slotOf(a), y = slotOf(b);
    if (x && y) {
      auto arg = cast<BlockArgument>(x->first);
      if (arg.getOwner() != cast<BlockArgument>(y->first).getOwner())
        return false;
      std::pair<Slot, Slot> pair(*x, *y);
      if (llvm::is_contained(assumedEqual, pair))
        return true;
      assumedEqual.push_back(pair);
      auto [entry, back] = loops.lookup(arg.getOwner());
      bool ok = true;
      for (Block *pred : {entry, back}) {
        Value p = incoming(*x, pred), q = incoming(*y, pred);
        ok = ok && p && q && equal(p, q);
      }
      assumedEqual.pop_back();
      return ok;
    }
    Operation *p = a.getDefiningOp(), *q = b.getDefiningOp();
    if (!p || !q || p->getName() != q->getName() || !isPureOp(p) ||
        !isPureOp(q) || p->getNumOperands() != q->getNumOperands() ||
        p->getAttrDictionary() != q->getAttrDictionary() ||
        isa<LLVM::UndefOp, LLVM::PoisonOp, LLVM::FreezeOp>(p))
      return false;
    return llvm::all_of(llvm::zip(p->getOperands(), q->getOperands()),
                        [&](auto o) {
                          return equal(std::get<0>(o), std::get<1>(o));
                        });
  }

  const Loops &loops;
  SmallVector<Slot, 4> assumedShared;
  SmallVector<std::pair<Slot, Slot>, 4> assumedEqual;
  unsigned steps = 0;
};

struct NVPerLaneLoopRetirement
    : public mlir::triton::plugin::impl::NVPerLaneLoopRetirementBase<
          NVPerLaneLoopRetirement> {
  struct Match {
    Latch latch;
    llvm::SmallPtrSet<Block *, 8> blocks;
    bool nested = false;
  };

  void runOnOperation() override {
    SmallVector<Latch> pending;
    getOperation().walk([&](LLVM::CondBrOp branch) {
      if (auto latch = matchLatch(branch))
        pending.push_back(*latch);
    });

    removeSharedShuffles(pending);

    // A loop can be accepted only after the loops inside it. Go on until
    // nothing changes.
    SmallVector<Match> matches;
    AcceptedLoops accepted;
    DenseMap<Operation *, std::string> refused;
    for (bool changed = true; changed;) {
      changed = false;
      for (Latch &latch : pending) {
        if (accepted.contains(latch.branch->getBlock()))
          continue;
        LoopAnalysis loop(latch.branch, accepted);
        if (!loop.verify(latch.redux, latch.redux.getVal(), latch.pred,
                         latch.rhs)) {
          refused[latch.branch] = loop.getFailure().str();
          continue;
        }
        refused.erase(latch.branch);
        latch.branch->emitRemark()
            << "applying per-lane loop retirement (verified: "
            << loop.getNumLiveOuts()
            << " live-out value(s) frozen on inactive iterations, predicate "
               "monotone)";
        Match m{latch, {}};
        for (Block &b : *latch.branch->getParentRegion())
          if (loop.contains(&b))
            m.blocks.insert(&b);
        matches.push_back(std::move(m));
        accepted[latch.branch->getBlock()] = {latch.redux, latch.pred, latch.rhs,
                                              loop.getPreheader()};
        changed = true;
      }
    }
    for (Latch &latch : pending)
      if (auto it = refused.find(latch.branch); it != refused.end())
        latch.branch->emitRemark()
            << "loop left as it is, all lanes run until the last one is done: "
            << it->second;

    for (Match &m : matches)
      for (Match &outer : matches)
        if (&outer != &m &&
            outer.blocks.contains(m.latch.branch->getBlock()))
          m.nested = true;
    for (Match &m : matches)
      rewrite(m);
  }

  void removeSharedShuffles(ArrayRef<Latch> pending) {
    SharedValues::Loops loops;
    AcceptedLoops none;
    SmallVector<NVVM::ShflOp> shuffles;
    for (const Latch &latch : pending) {
      LoopAnalysis loop(latch.branch, none);
      auto edges = loop.getEdges();
      if (!edges)
        continue;
      loops[latch.branch->getBlock()] = *edges;
      for (Block &b : *latch.branch->getParentRegion())
        if (loop.contains(&b))
          llvm::append_range(shuffles, b.getOps<NVVM::ShflOp>());
    }
    SharedValues values(loops);
    llvm::SmallPtrSet<Operation *, 8> seen; // a nested one is there twice
    SmallVector<NVVM::ShflOp> useless;
    for (NVVM::ShflOp shuffle : shuffles)
      if (seen.insert(shuffle).second && !shuffle.getReturnValueAndIsValid() &&
          shuffle.getType() == shuffle.getVal().getType() &&
          values.isShared(shuffle.getVal()))
        useless.push_back(shuffle);
    for (NVVM::ShflOp shuffle : useless) {
      shuffle.replaceAllUsesWith(shuffle.getVal());
      shuffle.erase();
    }
  }

  // The block that branches to the loop and to nothing else. The code before
  // the loop may be another loop, whose exit is the header of this one: then
  // the edge gets a block of its own.
  static Block *getEntry(Match &m) {
    Block *header = m.latch.branch->getBlock();
    Block *pred = *llvm::find_if(header->getPredecessors(), [&](Block *b) {
      return !m.blocks.contains(b);
    });
    auto branch = dyn_cast<LLVM::CondBrOp>(pred->getTerminator());
    if (!branch)
      return pred;
    unsigned side = branch.getTrueDest() == header ? 0 : 1;
    MutableOperandRange passed = side == 0 ? branch.getTrueDestOperandsMutable()
                                           : branch.getFalseDestOperandsMutable();
    OpBuilder b(branch);
    Block *entry = b.createBlock(header);
    LLVM::BrOp::create(b, branch.getLoc(), OperandRange(passed), header);
    passed.clear();
    branch->setSuccessor(entry, side);
    return entry;
  }

  void rewrite(Match &m) {
    LLVM::CondBrOp branch = m.latch.branch;
    Location loc = branch.getLoc();

    // The condition of the lane, reusing the mask if the input is a plain one.
    Value z = m.latch.redux.getVal(), lane;
    unsigned width = z.getType().getIntOrFloatBitWidth();
    if (auto ext = z.getDefiningOp<LLVM::ZExtOp>())
      if (ext.getArg().getType().isInteger(1) &&
          LoopAnalysis::holds(m.latch.pred, APInt(width, 1), m.latch.rhs) &&
          !LoopAnalysis::holds(m.latch.pred, APInt(width, 0), m.latch.rhs))
        lane = ext.getArg();
    OpBuilder b(branch);
    if (!lane) {
      auto rhs = LLVM::ConstantOp::create(
          b, loc, z.getType(), b.getIntegerAttr(z.getType(), m.latch.rhs));
      lane = LLVM::ICmpOp::create(b, loc, m.latch.pred, z, rhs);
    }

    // Inside a loop that is itself rewritten, nothing needs the lanes to be
    // together, and the barrier would only make them wait.
    if (!m.nested) {
      // The lanes that enter the loop are the ones that meet at its exit.
      OpBuilder pb(getEntry(m)->getTerminator());
      auto activeMask = LLVM::InlineAsmOp::create(
          pb, loc, pb.getI32Type(), /*operands=*/ValueRange(),
          /*asm_string=*/"activemask.b32 $0;", /*constraints=*/"=r",
          /*has_side_effects=*/true, /*is_align_stack=*/false,
          LLVM::TailCallKind::None,
          LLVM::AsmDialectAttr::get(pb.getContext(), LLVM::AsmDialect::AD_ATT),
          /*operand_attrs=*/ArrayAttr());
      Block *exit = branch.getFalseDest();
      if (!exit->getSinglePredecessor()) {
        // Others enter the exit too: put the barrier on the way to it.
        Block *landing = b.createBlock(exit);
        LLVM::BrOp::create(b, loc, branch.getFalseDestOperands(), exit);
        branch.getFalseDestOperandsMutable().clear();
        branch->setSuccessor(landing, 1);
        exit = landing;
      }
      OpBuilder eb(exit, exit->begin());
      NVVM::SyncWarpOp::create(eb, loc, activeMask.getRes());
    }

    branch.getConditionMutable().assign(lane);
    m.latch.anyCmp.erase();
    m.latch.redux.erase();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Plugin entry point
//===----------------------------------------------------------------------===//

static void addPerLaneRetirePass(mlir::PassManager *pm,
                                 const std::vector<std::string> &args) {
  pm->addPass(mlir::triton::plugin::createNVPerLaneLoopRetirement());
}

static void registerPerLaneRetirePass() {
  ::mlir::registerPass([]() -> std::unique_ptr<::mlir::Pass> {
    return mlir::triton::plugin::createNVPerLaneLoopRetirement();
  });
}

using namespace mlir::triton;

TRITON_PLUGIN_API plugin::PluginInfo *tritonGetPluginInfo() {
  static plugin::PassInfo pass = {"nv_per_lane_loop_retirement", "0.2.1",
                                  addPerLaneRetirePass,
                                  registerPerLaneRetirePass};
  static plugin::PassInfo passes[] = {pass};
  static plugin::PluginInfo info = {TRITON_PLUGIN_API_VERSION,
                                    "PerLaneLoopRetirement",
                                    "0.2.1",
                                    passes,
                                    1,
                                    nullptr,
                                    0,
                                    nullptr,
                                    0,
                                    TRITON_VERSION};
  return &info;
}
