#include "ir.hpp"

#include <array>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        // 简单前端直接构造 IR，每个返回值是当前程序里的一个节点编号。
        factor::Program program;
        const auto close = program.input("close");
        const auto open = program.input("open");
        const auto high = program.input("high");
        const auto low = program.input("low");
        const auto volume = program.input("volume");

        // 两个常量仍然生成一次乘法，留作后面添加常量折叠时的观察对象。
        const auto two = program.constant(2.0);
        const auto quarter = program.constant(0.25);
        const auto epsilon = program.mul(two, quarter);

        // 第一条公式 f1 = (close-open) / (high-low+0.5)。
        const auto spread_for_f1 = program.sub(close, open);
        const auto range = program.sub(high, low);
        const auto denominator = program.add(range, epsilon);
        program.output("f1", program.div(spread_for_f1, denominator));

        // 第二条公式重新构造 close-open，之后的 CSE 可以用它展示重复计算消除。
        const auto spread_for_f2 = program.sub(close, open);
        program.output("f2", program.mul(spread_for_f2, volume));
        program.dump(std::cout);

        // 三行可以看作同一时点的三只股票，所有输入列都必须提供三项。
        const std::array close_data{12.0, 20.0, 8.0};
        const std::array open_data{10.0, 16.0, 9.0};
        const std::array high_data{13.5, 22.0, 10.5};
        const std::array low_data{10.0, 14.5, 7.0};
        const std::array volume_data{100.0, 200.0, 50.0};
        const factor::Inputs inputs{
            {"close", close_data}, {"open", open_data}, {"high", high_data},
            {"low", low_data}, {"volume", volume_data},
        };
        const auto results = factor::interpret(program, inputs, close_data.size());

        // 本例的数值都能精确表示，逐项核对手算结果，Release 构建也会执行检查。
        const std::vector expected_f1{0.5, 0.5, -0.25};
        const std::vector expected_f2{200.0, 800.0, -50.0};
        if (results.size() != 2 || results[0].name != "f1" || results[1].name != "f2"
            || results[0].values != expected_f1 || results[1].values != expected_f2) {
            throw std::runtime_error("interpreter result does not match the example");
        }
        for (const auto& result : results) {
            std::cout << result.name << " =";
            for (double value : result.values) {
                std::cout << ' ' << value;
            }
            std::cout << '\n';
        }
        std::cout << "example verified\n";
    } catch (const std::exception& error) {
        // 构图和解释执行的错误统一在示例入口报告。
        std::cerr << error.what() << '\n';
        return 1;
    }
}
