#include <catch2/catch_test_macros.hpp>

#include "rendering/Image.h"

using namespace engine;

TEST_CASE("Mip level count goes down to 1x1", "[rendering][image]") {
    REQUIRE(mip_level_count(1, 1) == 1);
    REQUIRE(mip_level_count(2, 2) == 2);
    REQUIRE(mip_level_count(2048, 2048) == 12);
    REQUIRE(mip_level_count(300, 17) == 9);
}

TEST_CASE("Mips average in linear space for sRGB images", "[rendering][image]") {
    // 2x2 image: two black and two white texels. The linear average is 0.5, which is
    // sRGB 188, not the naive byte average 128.
    ImageRgba8 img;
    img.width = 2;
    img.height = 2;
    img.mips.push_back({0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255});
    generate_mips(img, /*srgb=*/true);
    REQUIRE(img.mips.size() == 2);
    REQUIRE(img.mips[1].size() == 4);
    REQUIRE(img.mips[1][0] == 188);
    REQUIRE(img.mips[1][3] == 255);  // alpha is averaged linearly

    ImageRgba8 lin = img;
    lin.mips.resize(1);
    generate_mips(lin, /*srgb=*/false);
    REQUIRE(lin.mips[1][0] == 128);
}

TEST_CASE("Mips of non-square, odd-sized images have the right sizes", "[rendering][image]") {
    ImageRgba8 img;
    img.width = 5;
    img.height = 2;
    img.mips.push_back(std::vector<std::uint8_t>(5 * 2 * 4, 100));
    generate_mips(img, true);
    REQUIRE(img.mips.size() == 3);
    REQUIRE(img.mips[1].size() == 2 * 1 * 4);
    REQUIRE(img.mips[2].size() == 1 * 1 * 4);
    REQUIRE(img.mips[2][0] == 100);  // a constant image stays constant
}
