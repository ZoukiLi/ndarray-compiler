import numpy as np

import factor_compiler as fc


def sales(price, cost, qty):
    # 同一个 Python 函数可以用 ndarray 直接求值，也可以用符号列构建 IR。
    spread = price - cost
    return {"profit": spread * qty, "margin": spread / price}


if __name__ == "__main__":
    kernel = fc.compile(sales)
    columns = (np.array([80., 40.]), np.array([60., 35.]), np.array([3., 2.]))
    result = kernel(*columns)
    # 用真实的 NumPy 执行作参照，比较两个具名输出。
    for name, expected in sales(*columns).items():
        np.testing.assert_array_equal(result[name], expected)
        print(f"{name} = {result[name].tolist()}")
