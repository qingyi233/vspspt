// Known byte vectors exercise the standalone native codec, including both pad widths.
#include "base64.h"
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

int main() {
    struct Example { std::string bytes, encoded; };
    const Example cases[] = {{"", ""}, {"f", "Zg=="}, {"fo", "Zm8="},
                             {"foo", "Zm9v"}, {"foobar", "Zm9vYmFy"},
                             {std::string("\0\xff\x80", 3), "AP+A"}};
    for (const auto& sample : cases) {
        int length = -1;
        std::unique_ptr<char, decltype(&free)> encoded(
            base64(sample.bytes.data(), static_cast<int>(sample.bytes.size()), &length), free);
        if (!encoded || length != static_cast<int>(sample.encoded.size()) || sample.encoded != encoded.get()) {
            std::cerr << "Incorrect encoding for vector " << sample.encoded << '\n';
            return 1;
        }
        std::unique_ptr<unsigned char, decltype(&free)> decoded(
            unbase64(sample.encoded.data(), length, &length), free);
        if (length != static_cast<int>(sample.bytes.size()) ||
            (length && (!decoded || std::memcmp(decoded.get(), sample.bytes.data(), length) != 0))) {
            std::cerr << "Incorrect decoding for vector " << sample.encoded << '\n';
            return 1;
        }
    }
}
