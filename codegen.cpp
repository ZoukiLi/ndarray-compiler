#include "ir.hpp"
#include "array_codegen.hpp"

#include <bit>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// 前端按创建顺序传来节点。名称留在 Python 侧，跨语言只传操作和编号。
// 所有算术、编号校验以及输出登记都复用基础实验的 Program。
factor::Program read_program(std::istream& in) {
    factor::Program program;
    std::string op;
    while (in >> op) {
        if (op == "input") {
            program.input("in" + std::to_string(program.nodes().size()));
        } else if (op == "constant") {
            std::uint64_t bits;
            if (!(in >> std::hex >> bits >> std::dec)) throw std::runtime_error("invalid constant");
            program.constant(std::bit_cast<double>(bits));
        } else if (op == "output") {
            factor::ValueId id;
            if (!(in >> id)) throw std::runtime_error("invalid output");
            program.output("out" + std::to_string(program.outputs().size()), id);
        } else {
            factor::ValueId a, b;
            if (!(in >> a >> b)) throw std::runtime_error("invalid operands");
            if (op == "add") program.add(a, b);
            else if (op == "sub") program.sub(a, b);
            else if (op == "mul") program.mul(a, b);
            else if (op == "div") program.div(a, b);
            else throw std::runtime_error("unknown operation: " + op);
        }
    }
    return program;
}

// 这个 CPU 函数接收行数，以及两个数组地址表。每列的首地址只在循环前取一次。
void emit_llvm(const factor::Program& program, std::ostream& out) {
    out << "define void @factor_run(i64 %rows, ptr %inputs, ptr %outputs) {\nentry:\n";
    auto load_column = [&](const std::string& name, const char* table, std::size_t slot) {
        out << "  %" << name << ".slot = getelementptr ptr, ptr %" << table << ", i64 " << slot << '\n'
            << "  %" << name << " = load ptr, ptr %" << name << ".slot\n";
    };
    const auto nodes = program.nodes();
    std::size_t input_slot = 0;
    for (std::size_t id = 0; id < nodes.size(); ++id) {
        if (nodes[id].op == factor::Op::Input) {
            load_column("in" + std::to_string(id), "inputs", input_slot++);
        }
    }
    for (std::size_t i = 0; i < program.outputs().size(); ++i) {
        load_column("out" + std::to_string(i), "outputs", i);
    }
    out << "  %empty = icmp eq i64 %rows, 0\n  br i1 %empty, label %done, label %loop\n"
        << "loop:\n  %row = phi i64 [0, %entry], [%next, %loop]\n";

    // 一个 IR 节点对应本行的一个值。常量保留 double 位模式，共享节点可重复引用。
    std::vector<std::string> values;
    for (const factor::Node& node : nodes) {
        const auto id = std::to_string(values.size());
        std::string value = "%v" + id;
        const char* instruction = nullptr;
        switch (node.op) {
        case factor::Op::Input:
            out << "  %p" << id << " = getelementptr double, ptr %in" << id << ", i64 %row\n"
                << "  " << value << " = load double, ptr %p" << id << ", align 1\n";
            break;
        case factor::Op::Constant: {
            std::ostringstream literal;
            literal << "0x" << std::hex << std::setfill('0') << std::setw(16)
                    << std::bit_cast<std::uint64_t>(node.number);
            value = literal.str();
            break;
        }
        case factor::Op::Add:      instruction = "fadd"; break;
        case factor::Op::Subtract: instruction = "fsub"; break;
        case factor::Op::Multiply: instruction = "fmul"; break;
        case factor::Op::Divide:   instruction = "fdiv"; break;
        }
        if (instruction) {
            out << "  " << value << " = " << instruction << " double "
                << values[node.left] << ", " << values[node.right] << '\n';
        }
        values.push_back(std::move(value));
    }

    // 写完本行所有输出，再前进一行。零行直接从入口跳到 done。
    for (std::size_t i = 0; i < program.outputs().size(); ++i) {
        out << "  %dst" << i << " = getelementptr double, ptr %out" << i << ", i64 %row\n"
            << "  store double " << values[program.outputs()[i].value] << ", ptr %dst" << i << ", align 1\n";
    }
    out << "  %next = add i64 %row, 1\n  %end = icmp eq i64 %next, %rows\n"
        << "  br i1 %end, label %done, label %loop\ndone:\n  ret void\n}\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--array") {
            factor::arrays::ArrayGraph graph;
            graph.read(std::cin);
            factor::arrays::Generator generator(graph);
            std::cout << generator.generate();
        } else {
            emit_llvm(read_program(std::cin), std::cout);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
