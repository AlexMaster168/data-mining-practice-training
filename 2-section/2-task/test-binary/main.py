def convert_base(num, to_base=10, from_base=10):
    n = int(num, from_base) if isinstance(num, str) else num
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    res = ""
    while n > 0:
        n, m = divmod(n, to_base)
        res += alphabet[m]
    return res[::-1]


def generate_models(start, end, num_bits):
    models = {}
    for i in range(start, end + 1):
        binary = [(i >> j) & 1 for j in range(num_bits - 1, -1, -1)]
        models[i] = binary
    return models


def convert_decimal_range(start, end, to_base=10):
    results = {}
    for i in range(start, end + 1):
        converted = convert_base(i, to_base=to_base)
        results[i] = converted
    return results


start_num = 0
end_num = 15
to_base = 2

results = convert_decimal_range(start_num, end_num, to_base)
print(results)
