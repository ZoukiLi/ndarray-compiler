// LLVM 20 New Pass Manager 插件。阅读顺序：matchSquare → widenSquare → run。
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"

#include <cstdint>
#include <optional>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {
struct SquareLoop {
    BasicBlock *entry, *body, *exit;
    PHINode *index;
    Value *length;
    Argument *input, *output;
};

// 统一两种来源的循环：手写 IR 用 i != n，Clang 从 C++ for 生成 i < n。
// 这里已限定无符号计数从 0 起、步长为 1，所以两种条件访问同一区间。
Value* iterationLimit(BranchInst* branch, BasicBlock* body, BasicBlock* exit, Value* i) {
    if (!branch || !branch->isConditional()) return nullptr;
    bool enterOnTrue = branch->getSuccessor(0) == body;
    if (branch->getSuccessor(enterOnTrue ? 1 : 0) != exit ||
        branch->getSuccessor(enterOnTrue ? 0 : 1) != body) return nullptr;
    auto* cmp = dyn_cast<ICmpInst>(branch->getCondition());
    if (!cmp) return nullptr;
    auto pred = enterOnTrue ? cmp->getPredicate() : cmp->getInversePredicate();
    unsigned pos = cmp->getOperand(0) == i ? 0 : 1;
    if (cmp->getOperand(pos) != i) return nullptr;
    if (pos == 1) pred = ICmpInst::getSwappedPredicate(pred);
    if (pred != ICmpInst::ICMP_NE && pred != ICmpInst::ICMP_ULT) return nullptr;
    return cmp->getOperand(1 - pos);
}

// 只接受直接以函数参数为基址的 double 数组，用同一个 i 对输入和输出寻址。
Argument* arrayBase(Value* address, PHINode* index) {
    auto* gep = dyn_cast<GetElementPtrInst>(address);
    if (!gep || gep->getPointerAddressSpace() != 0 || !gep->getSourceElementType()->isDoubleTy() ||
        gep->getNumIndices() != 1 || gep->getOperand(1) != index) return nullptr;
    return dyn_cast<Argument>(gep->getPointerOperand());
}

std::optional<SquareLoop> matchSquare(Loop& loop) {
    // ① 控制流：入口跳过空数组；单块循环从 0 开始，i 每次加 1，到 n 时退出。
    auto* body = loop.getHeader();
    auto* entry = loop.getLoopPredecessor();
    auto* exit = loop.getExitBlock();
    if (loop.getNumBlocks() != 1 || !entry || !exit || !exit->phis().empty())
        return std::nullopt;
    auto* guard = dyn_cast<BranchInst>(entry->getTerminator());
    auto* latch = dyn_cast<BranchInst>(body->getTerminator());
    auto* index = dyn_cast<PHINode>(&body->front());
    if (!index || !index->getType()->isIntegerTy(64) || index->getNumIncomingValues() != 2)
        return std::nullopt;
    auto* initial = index->getIncomingValueForBlock(entry);
    auto* next = index->getIncomingValueForBlock(body);
    if (!match(initial, m_Zero()) || !match(next, m_c_Add(m_Specific(index), m_One())))
        return std::nullopt;
    auto* length = iterationLimit(guard, body, exit, initial);
    if (!length || iterationLimit(latch, body, exit, next) != length) return std::nullopt;

    // ② 数据流：一次普通读取 → 值乘自身 → 一次普通写入。只认这九条指令
    //（phi、两个地址、load、fmul、store、递增、比较、分支），额外操作留给原循环。
    if (body->size() != 9) return std::nullopt;
    StoreInst* store = nullptr;
    for (auto& inst : *body)
        if (auto* candidate = dyn_cast<StoreInst>(&inst)) store = candidate;
    if (!store || !store->isSimple()) return std::nullopt;
    auto* multiply = dyn_cast<BinaryOperator>(store->getValueOperand());
    if (!multiply || multiply->getOpcode() != Instruction::FMul ||
        multiply->getOperand(0) != multiply->getOperand(1))
        return std::nullopt;
    auto* load = dyn_cast<LoadInst>(multiply->getOperand(0));
    if (!load || !load->isSimple() || !load->getType()->isDoubleTy() ||
        load->getParent() != body) return std::nullopt;
    auto* input = arrayBase(load->getPointerOperand(), index);
    auto* output = arrayBase(store->getPointerOperand(), index);
    // 移动相邻迭代的读写需要独立性。这个实验只接受两个不同的 noalias 参数。
    if (!input || !output || input == output || !input->hasNoAliasAttr() ||
        !output->hasNoAliasAttr()) return std::nullopt;
    return SquareLoop{entry, body, exit, index, length, input, output};
}

void widenSquare(const SquareLoop& loop) {
    // ③ 改写：每轮处理四项。end 是不超过 n 的最大四的倍数，整组访问不会越界。
    auto* oldGuard = cast<BranchInst>(loop.entry->getTerminator());
    auto* empty = cast<ICmpInst>(oldGuard->getCondition());
    IRBuilder<> ir(oldGuard);
    auto* f = loop.body->getParent();
    auto* vectorBody = BasicBlock::Create(f->getContext(), "vec.body", f, loop.body);
    auto* tailCheck = BasicBlock::Create(f->getContext(), "tail.check", f, loop.body);
    auto* end = ir.CreateAnd(loop.length, ir.getInt64(~std::uint64_t{3}), "vec.end");
    ir.CreateCondBr(ir.CreateICmpNE(end, ir.getInt64(0)), vectorBody, tailCheck);
    oldGuard->eraseFromParent();
    if (empty->use_empty()) empty->eraseFromParent();

    ir.SetInsertPoint(vectorBody);
    auto* i = ir.CreatePHI(ir.getInt64Ty(), 2, "vec.i");
    i->addIncoming(ir.getInt64(0), loop.entry);
    auto* doubles = FixedVectorType::get(ir.getDoubleTy(), 4);
    auto* src = ir.CreateGEP(ir.getDoubleTy(), loop.input, i, "vec.src");
    auto* dst = ir.CreateGEP(ir.getDoubleTy(), loop.output, i, "vec.dst");
    auto* x = ir.CreateAlignedLoad(doubles, src, Align(1), "vec.x");
    ir.CreateAlignedStore(ir.CreateFMul(x, x, "vec.square"), dst, Align(1));
    auto* next = ir.CreateAdd(i, ir.getInt64(4), "vec.next");
    i->addIncoming(next, vectorBody);
    ir.CreateCondBr(ir.CreateICmpEQ(next, end), tailCheck, vectorBody);

    // 原来的标量循环直接用作尾循环，只替换它的入口和初值。
    ir.SetInsertPoint(tailCheck);
    ir.CreateCondBr(ir.CreateICmpEQ(end, loop.length), loop.exit, loop.body);
    unsigned incoming = loop.index->getBasicBlockIndex(loop.entry);
    loop.index->setIncomingBlock(incoming, tailCheck);
    loop.index->setIncomingValue(incoming, end);
}

struct SquareVectorizePass : PassInfoMixin<SquareVectorizePass> {
    PreservedAnalyses run(Function& function, FunctionAnalysisManager& analyses) {
        auto& loops = analyses.getResult<LoopAnalysis>(function);
        if (function.hasFnAttribute(Attribute::StrictFP) || loops.getTopLevelLoops().size() != 1)
            return PreservedAnalyses::all();
        auto square = matchSquare(*loops.getTopLevelLoops().front());
        if (!square) return PreservedAnalyses::all();
        widenSquare(*square);
        // 控制流已经变化，之前的 LoopInfo 要由后续 pass 重新计算。
        return PreservedAnalyses::none();
    }
};
} // namespace

void registerSquarePass(PassBuilder& builder) {
    builder.registerPipelineParsingCallback(
        [](StringRef name, FunctionPassManager& passes,
           ArrayRef<PassBuilder::PipelineElement>) {
            if (name != "square-vectorize") return false;
            passes.addPass(SquareVectorizePass{});
            return true;
        });
}
