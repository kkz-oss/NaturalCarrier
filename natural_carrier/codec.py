"""32-bit payload, eight extended Hamming blocks, column-major transmission."""


def check(bits, size):
    if not isinstance(bits, str) or len(bits) != size or set(bits) - set("01"):
        raise ValueError(f"expected {size} binary digits")


def encode(payload):
    check(payload, 32)
    words = []
    for i in range(0, 32, 4):
        a, b, c, d = map(int, payload[i:i + 4])
        word = [a ^ b ^ d, a ^ c ^ d, a, b ^ c ^ d, b, c, d]
        words.append(word + [sum(word) % 2])
    return "".join(str(x) for column in zip(*words) for x in column)


def decode(bits):
    check(bits, 64)
    corrected = detected = 0
    result = []
    for i in range(8):
        block = list(map(int, bits[i::8]))
        syndrome = 0
        for j, bit in enumerate(block[:7], 1):
            if bit:
                syndrome ^= j
        if sum(block) % 2:
            block[(syndrome or 8) - 1] ^= 1
            corrected += 1
        elif syndrome:
            detected += 1  # fall back to the received systematic positions
        result.extend(str(block[j]) for j in (2, 4, 5, 6))
    return "".join(result), corrected, detected


def score(bits, payload, tau):
    expected = encode(payload)
    recovered, fixed, bad = decode(bits)
    wc = sum(a == b for a, b in zip(bits, expected)) / 64
    wm = sum(a == b for a, b in zip(recovered, payload)) / 32
    return dict(code_wsr=wc, payload_wsr=wm, decoded=recovered,
                corrected_blocks=fixed, uncorrectable_blocks=bad,
                flag=None if tau is None else wm >= tau)
