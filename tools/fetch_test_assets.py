#!/usr/bin/env python3
"""Downloads the rendering test assets into gitignored folders under examples/.

Test assets are for local testing only and are not stored in or distributed with the
repository. Every file is pinned by SHA256; a mismatch aborts.

    python3 -I tools/fetch_test_assets.py                 # download (about 60 MB)
    python3 -I tools/fetch_test_assets.py --ktx PATH/ktx  # also build KTX2 variants

Sources and licenses (recorded for reference; these files are not redistributed):
- Sponza, Khronos glTF-Sample-Assets commit 4995a638c96dbc94376d3d6164e70fee3ac7f7a2,
  https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza
  Model files: CRYENGINE Limited License Agreement (https://www.cryengine.com/ce-terms),
  copyright 2016 Crytek; metadata: CC-BY-4.0. -> examples/sponza/assets/Sponza/
- "Kloofendal 48d Partly Cloudy" 2k HDR, Poly Haven, Greg Zaal,
  https://polyhaven.com/a/kloofendal_48d_partly_cloudy, CC0 1.0. (The "pure sky" variant
  was rejected: its black lower hemisphere leaves downward-facing surfaces unlit.)
  -> examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr
- "Studio Small 09" 1k HDR, Poly Haven, https://polyhaven.com/a/studio_small_09, CC0 1.0.
  -> examples/hello/assets/environment/studio_small_09_1k.hdr
- Fox (animation test model: one skin of 24 joints, clips Survey, Walk, Run), Khronos
  glTF-Sample-Assets commit 4995a638c96dbc94376d3d6164e70fee3ac7f7a2,
  https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox
  Model: CC0 1.0 (low-poly fox by PixelMannen); rigging and animation: CC-BY 4.0 (@tomkranis
  on Sketchfab); glTF conversion: CC-BY 4.0 (@AsoboStudio and @scurest). Details in the
  downloaded LICENSE.md and README.md. -> examples/sponza/assets/Fox/
- CesiumMan (animation test model: 19 joints, one clip; vertex data is Z-up under a rotated
  armature), same commit, https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan
  CC-BY 4.0, (c) Cesium; the Cesium logo on its texture is a trademark (excluded from the
  license). -> examples/sponza/assets/CesiumMan/
- AnimatedMorphCube (morph target test model: two targets with position, normal and tangent
  deltas, one weights clip), same commit,
  https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/AnimatedMorphCube
  Model files: CC0 1.0; LICENSE.md and README.md: CC-BY 4.0 (Khronos). -> examples/sponza/assets/AnimatedMorphCube/

The animation models are downloaded next to Sponza (the gitignored download folder). When a
game folder examples/animation/ exists (it needs a .gitignore with "assets/"), they are copied
to examples/animation/assets/ as well, with FoxRootMotion.gltf (the Fox plus WalkForward and
RunForward clips whose hip moves forward, for root motion; generated here) and a stone slab
for the ramps (generated). The Fox is also copied to examples/terrain/assets/ and
examples/ocean/assets/ (the walking character of those games). examples/ocean/assets/props/ also
gets a crate and a barrel that this script generates (simple glTF meshes with flat materials,
written here, nothing downloaded).

The files that examples/collector needs are also copied to examples/collector/assets/ (run
with --ktx first if you want it to use the KTX2 Sponza: it is copied when present).

--ktx: encodes every Sponza texture as KTX2 / Basis Universal UASTC (full mip chain, Zstd
supercompression; base color and emissive tagged sRGB, the rest linear) with the
KTX-Software `ktx` CLI and writes Sponza/Sponza_ktx2.gltf, which references them through
KHR_texture_basisu. The engine transcodes UASTC to ASTC 4x4 (Apple) or BC7 at load time.
Getting `ktx`: https://github.com/KhronosGroup/KTX-Software/releases, or
  conan install --requires=ktx/4.4.2 -o "ktx/*:tools=True" -s compiler.cppstd=17 \
      -s build_type=Release --build=missing --deployer=direct_deploy
(the KTX tools need C++17, so the engine's own Conan graph builds the library only).

examples/effects/assets/ also gets the Fox (a skinned mesh emitter) and generated props: a
statue (a torus knot on a pedestal), a crate and a 4 x 4 rune flipbook PNG (painted here, CC0).

examples/fluid/assets/ (Phase 9d, if that game folder exists) gets a courtyard with a sunken
pool, a fountain column, a wooden bucket and a ball, all generated here (meshes and painted
PNG textures, nothing downloaded; CC0 like the rest of the generated props).

examples/destruction/assets/ (Phase 11, if that game folder exists) gets a ground slab, a brick wall,
a stone pillar and a cannonball, generated here the same way.

It also runs tools/generate_sounds.py: the examples' sound effects and music, synthesized (WAV files
in examples/collector/assets/sounds/ and examples/destruction/assets/sounds/).

examples/drone/ (if that game folder exists) then gets copies of the destruction arena pieces
(assets/arena/), its sounds (assets/sounds/) and the studio HDR (assets/environment/). The drone
model itself (assets/drone/drone.glb) is in the repository, made by examples/drone/tools/make_drone.py.

examples/scan_cove/ (if that game folder exists) gets four CC0 Poly Haven scans of the "Smugglers Cove"
collection (https://polyhaven.com/a/coastal_cliff_04, coast_land_rocks_02, coast_rocks_02,
coast_line_01; 2k textures, full-resolution meshes, about 165 MB), downloaded next to the vegetation
models and copied to assets/scans/; they are drawn as virtual geometry.

examples/lake/ (if that game folder exists) gets its valley heightmap, the old road and its props (dam, spillway,
village, bridge, jetty, boats), generated by its own tools (examples/lake/tools/make_valley.py and make_props.py,
which this script runs), the generated pine, the Poly Haven boulder, and its sounds (generate_sounds.py).

At the end it lists the examples whose scenes have a `lightmaps` component: they need
`engine examples/<name> --bake-lighting` after fetching (the bake is not stored).
"""
import argparse
import base64
import math
import struct
import concurrent.futures
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import urllib.request
import random
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPONZA_COMMIT = "4995a638c96dbc94376d3d6164e70fee3ac7f7a2"
SPONZA_BASE = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/{SPONZA_COMMIT}/Models/Sponza"
SPONZA_DIR = ROOT / "examples/sponza/assets/Sponza"
SAMPLE_BASE = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/{SPONZA_COMMIT}/Models"
FOX_DIR = ROOT / "examples/sponza/assets/Fox"
CESIUM_MAN_DIR = ROOT / "examples/sponza/assets/CesiumMan"
MORPH_CUBE_DIR = ROOT / "examples/sponza/assets/AnimatedMorphCube"
POLYHAVEN = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr"

# (url, destination, sha256)
FILES = [
    (f"{POLYHAVEN}/2k/kloofendal_48d_partly_cloudy_2k.hdr",
     ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr",
     "3fbd33f279f29bd64925c1dd3214fd46c627493d21f1100248b6b1098da4d06e"),
    (f"{POLYHAVEN}/1k/studio_small_09_1k.hdr",
     ROOT / "examples/hello/assets/environment/studio_small_09_1k.hdr",
     "e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45"),
    (f"{SPONZA_BASE}/LICENSE.md", SPONZA_DIR / "LICENSE.md",
     "5e81ddd42dc33f3f9c1c7733f6a606342e7103350dd6be9671f6947721e3496d"),
]
SPONZA_FILES = [
    ("10381718147657362067.jpg", "c119be5aae2419a8120fd17691033ca28e0b5546cef7e31d40f6dec1543affee"),
    ("10388182081421875623.jpg", "c915c9cc8be8f198ab1cc3bc68c2f6c694b88432f381a8f27935d480141ae8f5"),
    ("11474523244911310074.jpg", "23c32277c33d8eac091cd73daf81561ebe3640eede49b037546ed5c244a01347"),
    ("11490520546946913238.jpg", "98e4c4a091fea684cd693f3ae7ebe83e491969b501b4cd6e1fdd6a3cc1fa5cab"),
    ("11872827283454512094.jpg", "da2a0b308b4d6d57ffbcf4bb7509d4afe91156d5d86d0396e83d7cac883a4857"),
    ("11968150294050148237.jpg", "bee42826d56d3ff719c4908c11ef65584fbe19e08273862fde7ec1408e44ba25"),
    ("1219024358953944284.jpg", "9cbd61fcb8047f1c21450eff05207b29d71824edd75483267b5fbc2f7b21378c"),
    ("12501374198249454378.jpg", "fe640b8875c8ff04f4ec427274d2e799b703cff384b9c2dafef63b61d05f34fa"),
    ("13196865903111448057.jpg", "8c26ae9523cfae7a062fd074f74e0ddbb61630772f9a2130489e1d6e4724c38b"),
    ("13824894030729245199.jpg", "9158388312a76ba25a40d3b57978e1ace224882e53198a766494d98f9118aeba"),
    ("13982482287905699490.jpg", "b91209e6ede0b905565bd719d6e27533abc7a5930d031a454f9aae65771fc4b0"),
    ("14118779221266351425.jpg", "994ba4e063564d75350ceec1381347a620baef75f9ca689e28718a88c3e3bd88"),
    ("14170708867020035030.jpg", "55cbda42c13377a71cb8ee78406309e888f56bc85af9473ca84a6097f2252166"),
    ("14267839433702832875.jpg", "d14f693c5cf7d1e506865488fdb68daadd42bbdcb0c534e2f96ccfd747e46a60"),
    ("14650633544276105767.jpg", "e8b68080eb4c5709536dfb7858d595d51d4bb725003e11b0f383acf76a7e05a3"),
    ("15295713303328085182.jpg", "5bbd0cbf2da7416d5620514ebb0c4837b0ccc841b649cf4070281aa333ff8520"),
    ("15722799267630235092.jpg", "8511ada3c77ed171a21d58362d996b20cfa6c632fe4c95c3a8614e410e623a31"),
    ("16275776544635328252.png", "d6df943a0dcf535d9dfb009c2833e0c7dc21939cfe3a2c10316c552b3dc3441b"),
    ("16299174074766089871.jpg", "21d5f7ab6a7d05200b76165771fb3c5f14d006236a9dd27fff9eb92b69de4fa6"),
    ("16885566240357350108.jpg", "5562f0e76ca213d72295e48b8a14a59ee1971f58a47f95e5c022a4e78371c5aa"),
    ("17556969131407844942.jpg", "cb09708202859d08764601acc9c9ea3b5254b2c4fd39dcc6b6055768c77aee9b"),
    ("17876391417123941155.jpg", "005b774a968c1f6af00e4bf97afd668a6a045126a94f524df722ba19edc77d61"),
    ("2051777328469649772.jpg", "0f25b73991003300bd5e2c8fcbc46ec4e2788a8deb42321f575d5187aee21b85"),
    ("2185409758123873465.jpg", "88861c8c7f10517c1d7942f316aae3b74dc5b8ae2faa2021d9dfe9d2c09fb24f"),
    ("2299742237651021498.jpg", "da92fd0303571290c36b0f655f357fda77015b788613c65b18346480e1bd8324"),
    ("2374361008830720677.jpg", "782c48410db52360083719a48f8d15d29aa5cd4beeb817f1fd195083b2feb60a"),
    ("2411100444841994089.jpg", "12e1f2ea3c2714a6ec455fa8e623a702e33ef95765ebd09f7874a68fa55fd104"),
    ("2775690330959970771.jpg", "751606c94a5fe5bda3bf6709e7f6a74363bd7902bf2353d54e55ef3b50007487"),
    ("2969916736137545357.jpg", "dfa17f2dee2cd2d850585673d19d5cda477a63e21659b346d8730e80edd3b347"),
    ("332936164838540657.jpg", "782c48410db52360083719a48f8d15d29aa5cd4beeb817f1fd195083b2feb60a"),
    ("3371964815757888145.jpg", "d939d2e8bf11c2cf375154129f861b982c786b83db79cb9fde1a2b94b46caf62"),
    ("3455394979645218238.jpg", "967005ccfbf4d38f674df41aebb3e58ac1fdcd91f554ead7acfcc132372f8ec6"),
    ("3628158980083700836.jpg", "5a05dc004bbff7e6f89cffab57ae4f4fe2cf04dfbd22b52ec85cf17bf92c8855"),
    ("3827035219084910048.jpg", "1c2fc5ddaefc59763823f58d0450c00d114d89ab3d0ac395fd1316b664a8a56d"),
    ("4477655471536070370.jpg", "f0592537da8edc8476d9903f4ab1839d1a7ab0efa2507d303e8720b57bedf848"),
    ("4601176305987539675.jpg", "70eaa9efca842696271d2e4e04b1c77c087f8b5350d8d90940b800cc654b269a"),
    ("466164707995436622.jpg", "21bb124f5b5d4d5e9c8d9773cd31dedfc41b30eb302af36e7257cf930152908e"),
    ("4675343432951571524.jpg", "9d5fd79619a52db0232edb2287f5f05c0124c304355e3b035a4e48c0871090bf"),
    ("4871783166746854860.jpg", "259b6659cb2681e06ef04becd49298d379f2f25b2cc468acf0c2ade4d190637c"),
    ("4910669866631290573.jpg", "70eaa9efca842696271d2e4e04b1c77c087f8b5350d8d90940b800cc654b269a"),
    ("4975155472559461469.jpg", "fbdb7bcced57a005b84b4c3bbf744bae6309804cca51dabd9237e03a72fbc505"),
    ("5061699253647017043.png", "6fbdbf67d3501831ad3a4e2adbf3d27e4c3d13ba1d655e5861c3f39b5f899f65"),
    ("5792855332885324923.jpg", "9330cf1d51c8f6924b6c9ce09f2dedb21a82e1c7406c37d49ce95beca40bb3be"),
    ("5823059166183034438.jpg", "34b464edddbd2295b0ee23fa7a7a440a19456888c586acdc47032f841b302abd"),
    ("6047387724914829168.jpg", "c39c9f304c2605be791b4c0a58cd0f8eb20de2dd6a4a4af893c4eb112d158353"),
    ("6151467286084645207.jpg", "170f6c637ebd71a101244eb4d80c3dcf7063caf89e42053d3114d8aeca755cdf"),
    ("6593109234861095314.jpg", "70eaa9efca842696271d2e4e04b1c77c087f8b5350d8d90940b800cc654b269a"),
    ("6667038893015345571.jpg", "34f6408c6b8e8dc3c89d528e014ee3b254c7208c41339cfd15c4ae5151ad7cbe"),
    ("6772804448157695701.jpg", "1ea4f9bc86354d363ea8153df9b7593c3bd3da153c53b9624c1fd8a960cb3ebc"),
    ("7056944414013900257.jpg", "782c48410db52360083719a48f8d15d29aa5cd4beeb817f1fd195083b2feb60a"),
    ("715093869573992647.jpg", "d81efcb42b3a044595ca984cb46d941b159064bddae9a43ed8d9582db68d6b47"),
    ("7268504077753552595.jpg", "430758549ba2189d94f06abeaae092bfc0a1d8c22afc56f5caf3f99c5ee7407c"),
    ("7441062115984513793.jpg", "9edc7c1c73661658cd8ed7733728002d45fecd17cb37a962fb654ff1d8c1933d"),
    ("755318871556304029.jpg", "9f849f0510ca0df66ba1cba2380a6a1b481444d9e64b68da6b2ce202b54d9cec"),
    ("759203620573749278.jpg", "c76e66915ce3abaf2ce365b314cf1e1a95f77bd4791adebdad01ab5c93658d0a"),
    ("7645212358685992005.jpg", "da33886bb34e236f0ed9616ff40e87d87c4ab5ed458858e0d96839fa717978af"),
    ("7815564343179553343.jpg", "8ad0e8a9ca6de602225a527361bc718881de8741bc48927e27259a8803e7fed7"),
    ("8006627369776289000.png", "75328d1aac87f8539be2456e6a5392cef7c6d08476d75585eafcd334dbeee0c5"),
    ("8051790464816141987.jpg", "4f06c93f8e9f90be44a2e78847e57acec82bd793f58f7be7f86b088150730b88"),
    ("8114461559286000061.jpg", "06c6480e207ce64f9e7c08df3f7f21638da7da43f77682657f4c823acd8c81a5"),
    ("8481240838833932244.jpg", "1da7664b7b88ae58386a6e6b5eca2829537818061d704f002356d8fc483c1a28"),
    ("8503262930880235456.jpg", "c288a37ed8373d1132644873624b096a72ba81d03cda601e050a5de24ba13c39"),
    ("8747919177698443163.jpg", "8e90e94cadf80528a3df3496035d3c77900eba24d88b1c1d31c9dce77990fc44"),
    ("8750083169368950601.jpg", "73a94a12fb0a9ab4c75e40996c9a2d49ac45ac18a8c8ae81d5ceb1c8ae52d6dc"),
    ("8773302468495022225.jpg", "dc5bf5f3091b548f1dfe40410b1aa1e2e55d82e2d77ba57dbd1f92955a0d8ff8"),
    ("8783994986360286082.jpg", "93d495e33d754c5723c910e322ac94108fc753b65af082a19be5252905aa741b"),
    ("9288698199695299068.jpg", "7f55814430f289e89c7d675c3db925eee904fbc566ff83f4b49904de53138e98"),
    ("9916269861720640319.jpg", "81b21b9352f1fb9ccfeaf237f8547b985ddbf0cfd7ade7a4a8670b73a72b2cb5"),
    ("Sponza.bin", "fdbdbfb6a76edeb6626f28a1401bc1536bb1c864131a64e90fbc3df2d2d191bd"),
    ("Sponza.gltf", "646c10cbc8fab990ca29f363e90e2d65155f3a3569506852eb1434a9465b9501"),
    ("white.png", "e2ab2939dda535ad28779e41c20c98368f630f29c5824a0a5a430f47b3b6da12"),
]
FILES += [(f"{SPONZA_BASE}/glTF/{name}", SPONZA_DIR / name, digest) for name, digest in SPONZA_FILES]
ANIMATION_FILES = [
    ("Fox/glTF/Fox.gltf", FOX_DIR / "Fox.gltf", "6ddcabf511c0257b87dedf6ac51f1bdb6f21e570eee5fa7c4fa6162d055cb002"),
    ("Fox/glTF/Fox.bin", FOX_DIR / "Fox.bin", "c7d0d8de28a84d5b25623037f88e063e1502495a2ee6c55f182c61161ad12f80"),
    ("Fox/glTF/Texture.png", FOX_DIR / "Texture.png", "61c8b109ee7f8bf262791933380fafb1465f7b51cbe6472c2d21eff0b31f83a1"),
    ("Fox/LICENSE.md", FOX_DIR / "LICENSE.md", "9ddaa2edd6a8f72117eec9709d38cd7d284f61f77752d342c32c828e61f78eae"),
    ("Fox/README.md", FOX_DIR / "README.md", "cf767a7943b12f3af0ea14a1b18947a45ed7a03c3e722678df33854d97df0f88"),
    ("CesiumMan/glTF/CesiumMan.gltf", CESIUM_MAN_DIR / "CesiumMan.gltf",
     "bbb66a129c906e015620197b683edbc6e7a27510169ffa5adec2114046f14919"),
    ("CesiumMan/glTF/CesiumMan_data.bin", CESIUM_MAN_DIR / "CesiumMan_data.bin",
     "2115d3c8df0519cea62f7def76d66d2346c5ac2216319859d3c79e3784dafd3f"),
    ("CesiumMan/glTF/CesiumMan_img0.jpg", CESIUM_MAN_DIR / "CesiumMan_img0.jpg",
     "35d278c7b7b0b9e22881b2c435e41ce8659f230c776ef8780b4a5087abbefaa1"),
    ("CesiumMan/LICENSE.md", CESIUM_MAN_DIR / "LICENSE.md",
     "709e02749c7c904c480d98f883cae63046f589031b5f22249544b13c159eedf6"),
    ("AnimatedMorphCube/glTF/AnimatedMorphCube.gltf", MORPH_CUBE_DIR / "AnimatedMorphCube.gltf",
     "0b910ed4b52fd9fbb565911fc7f9f285edb0f30fa4913a93143466d439d1092e"),
    ("AnimatedMorphCube/glTF/AnimatedMorphCube.bin", MORPH_CUBE_DIR / "AnimatedMorphCube.bin",
     "4aba93918adba56c1cc688a38c527bc647e26f2c386802e119b4d01b7250dd23"),
    ("AnimatedMorphCube/LICENSE.md", MORPH_CUBE_DIR / "LICENSE.md",
     "158a0614b84cd26077483730bd105ee62d5a8db2a7e4267db911c77a2ee0717c"),
    ("AnimatedMorphCube/README.md", MORPH_CUBE_DIR / "README.md",
     "b872b016a274f02a0060117976150b1180f4090aa5042e1b5861d5d178d0971d"),
]
FILES += [(f"{SAMPLE_BASE}/{src}", dest, digest) for src, dest, digest in ANIMATION_FILES]

# Phase 9c vegetation: CC0 Poly Haven models (1k textures), downloaded into the shared folder.
PH_MODELS = "https://dl.polyhaven.org/file/ph-assets/Models"
VEGETATION_DL = ROOT / "examples/sponza/assets/polyhaven"
VEGETATION_FILES = [
    (f"{PH_MODELS}/gltf/1k/boulder_01/boulder_01_1k.gltf", "boulder_01/boulder_01_1k.gltf",
     "51487934db898b4c24072780a451e34eca5c02e3ada24a62bbc600bbc4019e92"),
    (f"{PH_MODELS}/gltf/8k/boulder_01/boulder_01.bin", "boulder_01/boulder_01.bin",
     "7f5b06503d62bd95bfe9c6b8a354a5cc8ff04a4d271a8cf87a3e3125db4232d7"),
    (f"{PH_MODELS}/jpg/1k/boulder_01/boulder_01_diff_1k.jpg", "boulder_01/textures/boulder_01_diff_1k.jpg",
     "c38f0e918f6dc16b8d386ba3cdd89805c78320c119a1ceec85856f82b09a65b8"),
    (f"{PH_MODELS}/jpg/1k/boulder_01/boulder_01_arm_1k.jpg", "boulder_01/textures/boulder_01_arm_1k.jpg",
     "c57187c5746b6be913fa53846cb44ff78743e7ca5000f131c9627b99563c2b87"),
    (f"{PH_MODELS}/jpg/1k/boulder_01/boulder_01_nor_gl_1k.jpg", "boulder_01/textures/boulder_01_nor_gl_1k.jpg",
     "0810cf6e89d89bb6eb065b4d2e2855288f5dcbd2c15c6e40ab90d462021b50aa"),
    (f"{PH_MODELS}/gltf/1k/fern_02/fern_02_1k.gltf", "fern_02/fern_02_1k.gltf",
     "33974295ee19670af4877705fc7d91f33f42d6302f0d44a625e072271223031f"),
    (f"{PH_MODELS}/gltf/8k/fern_02/fern_02.bin", "fern_02/fern_02.bin",
     "fe1abb762bcbbc7ad9e86925c8080437a62add257d9280e9142fdc85c226e64c"),
    (f"{PH_MODELS}/jpg/1k/fern_02/fern_02_diff_1k.jpg", "fern_02/textures/fern_02_diff_1k.jpg",
     "a828a6e7b4c01c826911e2eac4b3afc7457dab7b3b392a31c681ed88b7d50029"),
    (f"{PH_MODELS}/jpg/1k/fern_02/fern_02_arm_1k.jpg", "fern_02/textures/fern_02_arm_1k.jpg",
     "ebfb5d76ce9cbdaec20bcd22dce9b755f0b1b8650ef29ca13555e3e6961025d7"),
    (f"{PH_MODELS}/jpg/1k/fern_02/fern_02_nor_gl_1k.jpg", "fern_02/textures/fern_02_nor_gl_1k.jpg",
     "45bce132c6e96a0864bc89ab5da51361ab3f4afa83a6669ae499ab5ca811f621"),
]
FILES += [(url, VEGETATION_DL / dest, digest) for url, dest, digest in VEGETATION_FILES]

# Virtual geometry: CC0 Poly Haven coastal scans (collection "Smugglers Cove", 2k textures; the
# meshes are the full scans, 0.5 to 1.5 M triangles each), for examples/scan_cove/.
SCAN_DL = ROOT / "examples/sponza/assets/polyhaven"
SCAN_MODELS = ("coastal_cliff_04", "coast_land_rocks_02", "coast_rocks_02", "coast_line_01")
SCAN_FILES = [
    (f"{PH_MODELS}/gltf/2k/coastal_cliff_04/coastal_cliff_04_2k.gltf", "coastal_cliff_04/coastal_cliff_04_2k.gltf",
     "b0b1298ae7399404a8be7e894ae68c120ebe55835b6ea6bba6c29bbc211b2919"),
    (f"{PH_MODELS}/gltf/8k/coastal_cliff_04/coastal_cliff_04.bin", "coastal_cliff_04/coastal_cliff_04.bin",
     "f7c3a18acc848552b91b0de931ba8439d5f2a8849bd0d4ac718878aa4a90abcf"),
    (f"{PH_MODELS}/jpg/2k/coastal_cliff_04/coastal_cliff_04_diff_2k.jpg", "coastal_cliff_04/textures/coastal_cliff_04_diff_2k.jpg",
     "ffb03e9b43a4c5c44b5894bb79db473acd1b9119a3243c60ccee2a3d834bec75"),
    (f"{PH_MODELS}/jpg/2k/coastal_cliff_04/coastal_cliff_04_arm_2k.jpg", "coastal_cliff_04/textures/coastal_cliff_04_arm_2k.jpg",
     "d341cd1cbb32d3d5e06d4f17bc500fe50d330cef5546fd3559f2a8aa08714446"),
    (f"{PH_MODELS}/jpg/2k/coastal_cliff_04/coastal_cliff_04_nor_gl_2k.jpg", "coastal_cliff_04/textures/coastal_cliff_04_nor_gl_2k.jpg",
     "66c0d6e808c9f4d5ce36608b253e54eea3bfff913f80902d64fe52ff2f5ee571"),
    (f"{PH_MODELS}/gltf/2k/coast_land_rocks_02/coast_land_rocks_02_2k.gltf", "coast_land_rocks_02/coast_land_rocks_02_2k.gltf",
     "976262bd7e645710ae85d94b76f5c84538684a0fede22ccfcdda5c49a6e21c4b"),
    (f"{PH_MODELS}/gltf/8k/coast_land_rocks_02/coast_land_rocks_02.bin", "coast_land_rocks_02/coast_land_rocks_02.bin",
     "e981af395c1a546c2244d95954b8d4406bd11e26047975772b88418f3728adc6"),
    (f"{PH_MODELS}/jpg/2k/coast_land_rocks_02/coast_land_rocks_02_diff_2k.jpg", "coast_land_rocks_02/textures/coast_land_rocks_02_diff_2k.jpg",
     "a8561f7a988646fb76d2d837c11fa76dbc88c52c7d9ed615ac6eb094cf47a666"),
    (f"{PH_MODELS}/jpg/2k/coast_land_rocks_02/coast_land_rocks_02_arm_2k.jpg", "coast_land_rocks_02/textures/coast_land_rocks_02_arm_2k.jpg",
     "e2271f9b0db4646b5d38586495c7ecba627d880f80706048751e5a61ec7736bd"),
    (f"{PH_MODELS}/jpg/2k/coast_land_rocks_02/coast_land_rocks_02_nor_gl_2k.jpg", "coast_land_rocks_02/textures/coast_land_rocks_02_nor_gl_2k.jpg",
     "cd2090efca0ec0faa94d67bd1c1e188b6452910d67a756244ef91fc19066b56d"),
    (f"{PH_MODELS}/gltf/2k/coast_rocks_02/coast_rocks_02_2k.gltf", "coast_rocks_02/coast_rocks_02_2k.gltf",
     "e88d65fbdd495c60078b8e61362e2d02d51916a13f19f37fa861907fde33195e"),
    (f"{PH_MODELS}/gltf/8k/coast_rocks_02/coast_rocks_02.bin", "coast_rocks_02/coast_rocks_02.bin",
     "ed06872c8d06f415cde38f6093dc555b175e73b54838f8f16c163c9bdfca05be"),
    (f"{PH_MODELS}/jpg/2k/coast_rocks_02/coast_rocks_02_diff_2k.jpg", "coast_rocks_02/textures/coast_rocks_02_diff_2k.jpg",
     "b8a1766dc3c665d2d4de3180d8ee616e4276be538fc7ab804e2b85d8ab2c5c04"),
    (f"{PH_MODELS}/jpg/2k/coast_rocks_02/coast_rocks_02_arm_2k.jpg", "coast_rocks_02/textures/coast_rocks_02_arm_2k.jpg",
     "9843167f68c1944285384d19c2ab48813cb05da0adc370c08f541382e61152d0"),
    (f"{PH_MODELS}/jpg/2k/coast_rocks_02/coast_rocks_02_nor_gl_2k.jpg", "coast_rocks_02/textures/coast_rocks_02_nor_gl_2k.jpg",
     "8fcab773d0b4e36c26b7ec3d7e3af9944252462e6896e0246fd4483b244b4a38"),
    (f"{PH_MODELS}/gltf/2k/coast_line_01/coast_line_01_2k.gltf", "coast_line_01/coast_line_01_2k.gltf",
     "7bccff2e6888782f447bf93915236c2cd5113473439427616598aa78e06dc998"),
    (f"{PH_MODELS}/gltf/8k/coast_line_01/coast_line_01.bin", "coast_line_01/coast_line_01.bin",
     "bc718c04d8fe6d9f305ea99b1de9ec91ab254d02cf2491255dc5d2cd9f16dd8e"),
    (f"{PH_MODELS}/jpg/2k/coast_line_01/coast_line_01_diff_2k.jpg", "coast_line_01/textures/coast_line_01_diff_2k.jpg",
     "958d85c53ea58081357c248544f65914d825abec09dfcd23a2178e2b6a959d98"),
    (f"{PH_MODELS}/jpg/2k/coast_line_01/coast_line_01_arm_2k.jpg", "coast_line_01/textures/coast_line_01_arm_2k.jpg",
     "f9685dbb5d849d00ca1789ea8bfaf9177554106034b2907b590b33f0c4733a98"),
    (f"{PH_MODELS}/jpg/2k/coast_line_01/coast_line_01_nor_gl_2k.jpg", "coast_line_01/textures/coast_line_01_nor_gl_2k.jpg",
     "5b88aee85b0d79f9a5b096614fad794d74c600e423a64ce7c0b5bf80152578c9"),
]
FILES += [(url, SCAN_DL / dest, digest) for url, dest, digest in SCAN_FILES]

# Game UI example: the Cinzel title font (SIL Open Font License 1.1), google/fonts pinned.
FONTS_COMMIT = "c64935d1d8d5d77cdc359e99f57ee2252e6ce07d"
FONTS_DL = ROOT / "examples/sponza/assets/fonts"
FILES += [
    (f"https://raw.githubusercontent.com/google/fonts/{FONTS_COMMIT}/ofl/cinzel/Cinzel%5Bwght%5D.ttf",
     FONTS_DL / "Cinzel.ttf", "f4d83d34d1f6c741193e4acf4b3dff9531e5a67b6aa65228d00a7db72a4e0f34"),
    (f"https://raw.githubusercontent.com/google/fonts/{FONTS_COMMIT}/ofl/cinzel/OFL.txt",
     FONTS_DL / "Cinzel-OFL.txt", "f2b3029aba64c378bf0963b62945eee15e564fe4330b934c8f2eb058282b5e83"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(item):
    url, dest, digest = item
    if dest.is_file() and sha256(dest) == digest:
        return f"ok      {dest.relative_to(ROOT)}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    actual = sha256(tmp)
    if actual != digest:
        tmp.unlink()
        raise RuntimeError(f"SHA256 mismatch for {url}: expected {digest}, got {actual}")
    tmp.replace(dest)
    return f"fetched {dest.relative_to(ROOT)}"


def place_collector_assets():
    """examples/collector/assets/ gets copies of the files the collector game needs (gitignored)."""
    dest = ROOT / "examples/collector/assets"
    sponza = dest / "Sponza"
    sponza.mkdir(parents=True, exist_ok=True)
    for src in SPONZA_DIR.iterdir():  # Sponza.gltf/.bin, textures, and Sponza_ktx2.gltf and *.ktx2 if built
        if src.is_file():
            shutil.copy2(src, sponza / src.name)
    shutil.copy2(ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr", dest)
    bottle = dest / "WaterBottle"
    bottle.mkdir(exist_ok=True)
    for name in ("WaterBottle.glb", "LICENSE.txt"):
        shutil.copy2(ROOT / "examples/hello/assets/WaterBottle" / name, bottle / name)
    print("placed examples/collector/assets/")


def place_effects_assets():
    """examples/effects/assets/ gets Sponza and the sky (gitignored)."""
    dest = ROOT / "examples/effects/assets"
    sponza = dest / "Sponza"
    sponza.mkdir(parents=True, exist_ok=True)
    for src in SPONZA_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, sponza / src.name)
    shutil.copy2(ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr", dest)
    fox = dest / FOX_DIR.name
    fox.mkdir(parents=True, exist_ok=True)
    for src in FOX_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, fox / src.name)
    generate_effects_props(dest)
    print("placed examples/effects/assets/ (Sponza, sky, Fox, generated statue, crates and flipbook)")


def torus_knot_part(name, p, q, radius, tube, segments, sides, material):
    """A (p, q) torus knot tube: the static mesh the effects example's particles emit from."""
    def curve(t):
        r = radius * (2.0 + math.cos(q * t)) / 3.0
        return [r * math.cos(p * t), radius * math.sin(q * t) / 3.0, r * math.sin(p * t)]

    pos, nrm, uvs, idx = [], [], [], []
    for i in range(segments + 1):
        t = 2.0 * math.pi * i / segments
        c, c2 = curve(t), curve(t + 1e-3)
        tangent = normalize3([c2[k] - c[k] for k in range(3)])
        side = normalize3([tangent[1] * 0.0 - tangent[2] * 1.0, tangent[2] * 0.0 - tangent[0] * 0.0,
                           tangent[0] * 1.0 - tangent[1] * 0.0])
        if abs(tangent[1]) > 0.99:
            side = [1.0, 0.0, 0.0]
        up = normalize3([side[1] * tangent[2] - side[2] * tangent[1], side[2] * tangent[0] - side[0] * tangent[2],
                         side[0] * tangent[1] - side[1] * tangent[0]])
        for j in range(sides + 1):
            a = 2.0 * math.pi * j / sides
            n = [math.cos(a) * side[k] + math.sin(a) * up[k] for k in range(3)]
            pos.append([c[k] + tube * n[k] for k in range(3)])
            nrm.append(n)
            uvs.append([i / segments * 8.0, j / sides])
    for i in range(segments):
        for j in range(sides):
            a = i * (sides + 1) + j
            b, c, d = a + 1, a + sides + 1, a + sides + 2
            idx += [a, c, b, b, c, d]
    return (name, pos, nrm, uvs, idx, material)


def paint_rune_flipbook(path, frame=128, columns=4, rows=4):
    """A 4 x 4 flipbook (16 frames of 128 px): a glowing rune ring that spins up and fades.
    Painted here pixel by pixel (CC0 like the other generated assets). White on transparent:
    the effect's color gradient tints it."""
    w, h = frame * columns, frame * rows
    px = bytearray(w * h * 4)
    count = columns * rows
    for f in range(count):
        t = f / (count - 1)
        ox, oy = (f % columns) * frame, (f // columns) * frame
        spin = 2.0 * math.pi * t * 0.75
        ring = 0.55 + 0.15 * t
        fade = math.sin(math.pi * min(1.0, t * 1.15)) ** 0.7
        for y in range(frame):
            v = (y + 0.5) / frame * 2.0 - 1.0
            for x in range(frame):
                u = (x + 0.5) / frame * 2.0 - 1.0
                r = math.hypot(u, v)
                if r > 1.0:
                    continue
                a = math.atan2(v, u) + spin
                # The ring, broken into six runes, with ticks pointing inwards.
                band = math.exp(-((r - ring) / 0.045) ** 2)
                runes = 0.5 + 0.5 * math.cos(6.0 * a)
                ticks = math.exp(-((r - ring + 0.12) / 0.03) ** 2) * (max(0.0, math.cos(12.0 * a)) ** 8)
                core = math.exp(-(r / (0.18 + 0.2 * t)) ** 2) * (1.0 - t)
                glow = math.exp(-((r - ring) / 0.2) ** 2) * 0.25
                value = min(1.0, (band * (0.35 + 0.65 * runes) + ticks + core + glow) * fade)
                i = ((oy + y) * w + ox + x) * 4
                px[i] = px[i + 1] = px[i + 2] = 255
                px[i + 3] = int(255 * value)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, w, h, px)


def generate_effects_props(dest):
    """The effects example's generated props: a statue (a torus knot on a pedestal) the aura
    particles emit from, a crate the sparks bounce off, and the rune flipbook."""
    props = dest / "props"
    props.mkdir(parents=True, exist_ok=True)
    gold, stone = pbr([0.85, 0.62, 0.25], 0.3, 1.0), pbr([0.42, 0.40, 0.37], 0.85)
    write_prop_gltf(props / "statue.gltf", [
        torus_knot_part("knot", 2, 3, 0.55, 0.09, 256, 16, gold),
        cylinder_part("pedestal", 0.3, -1.25, -0.3, 32, stone, caps=True),
    ])
    wood, dark = pbr([0.45, 0.28, 0.13], 0.8), pbr([0.24, 0.14, 0.07], 0.85)
    crate = [box_part("body", [0.47, 0.47, 0.47], [0, 0, 0], wood)]
    for a in (-1, 1):
        for b in (-1, 1):
            crate.append(box_part("edge_y", [0.05, 0.5, 0.05], [a * 0.46, 0, b * 0.46], dark))
            crate.append(box_part("edge_x", [0.5, 0.05, 0.05], [0, a * 0.46, b * 0.46], dark))
            crate.append(box_part("edge_z", [0.05, 0.05, 0.5], [a * 0.46, b * 0.46, 0], dark))
    write_prop_gltf(props / "crate.gltf", crate)
    paint_rune_flipbook(dest / "flipbooks" / "rune.png")


def place_animation_assets():
    """examples/animation/assets/ gets the animated models, Sponza and the sky, if that game folder exists (gitignored there)."""
    game = ROOT / "examples/animation"
    if not (game / "main.json").is_file():
        return
    sponza = game / "assets" / "Sponza"
    sponza.mkdir(parents=True, exist_ok=True)
    for src in SPONZA_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, sponza / src.name)
    shutil.copy2(ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr", game / "assets")
    for src_dir in (FOX_DIR, CESIUM_MAN_DIR, MORPH_CUBE_DIR):
        dest = game / "assets" / src_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for src in src_dir.iterdir():
            if src.is_file():
                shutil.copy2(src, dest / src.name)
    write_root_motion_fox(game / "assets" / FOX_DIR.name)
    props = game / "assets" / "props"
    props.mkdir(parents=True, exist_ok=True)
    # Slabs for the ramps of the foot IK demo (the scene tilts them; box colliders of the same size).
    stone = pbr([0.62, 0.55, 0.45], 0.85)
    write_prop_gltf(props / "slab.gltf", [box_part("slab", [1.0, 0.05, 0.75], [0, 0, 0], stone)])
    print("placed examples/animation/assets/ (with FoxRootMotion.gltf and a generated slab)")


# Forward speeds of the Fox's Walk and Run, in model units (cm) per second: the speed at which a
# hind foot slides back while it is planted, measured by sampling the clips (about 1.2 and 1.5 m/s).
FOX_ROOT_SPEEDS = {"Walk": 120.0, "Run": 150.0}


def write_root_motion_fox(fox_dir):
    """Writes FoxRootMotion.gltf next to Fox.gltf: the Fox with two more clips, WalkForward and
    RunForward, whose hip (b_Hip_01) moves forward at the speed the feet move (the original clips run
    in place). The extra keys go to FoxRootMotion.bin; everything else is shared with Fox.bin. These
    clips are the root motion test of examples/animation (CC-BY 4.0 like the Fox's animation)."""
    gltf = json.loads((fox_dir / "Fox.gltf").read_text())
    data = (fox_dir / "Fox.bin").read_bytes()
    hip = next(i for i, n in enumerate(gltf["nodes"]) if n.get("name") == "b_Hip_01")
    extra = bytearray()
    gltf["buffers"].append({"uri": "FoxRootMotion.bin", "byteLength": 0})

    def read(index):
        a = gltf["accessors"][index]
        view = gltf["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", 4 * n)
        return [struct.unpack_from(f"<{n}f", data, offset + k * stride) for k in range(a["count"])]

    for clip, speed in FOX_ROOT_SPEEDS.items():
        anim = next(a for a in gltf["animations"] if a["name"] == clip)
        channel = next(c for c in anim["channels"] if c["target"]["node"] == hip and c["target"]["path"] == "translation")
        sampler = dict(anim["samplers"][channel["sampler"]])
        times = [t[0] for t in read(sampler["input"])]
        keys = read(sampler["output"])
        # b_Root_00 turns the armature -90 degrees about X: the hip's local -Y is the model's +Z,
        # the way the fox faces.
        moved = [(k[0], k[1] - speed * t, k[2]) for k, t in zip(keys, times)]
        packed = b"".join(struct.pack("<3f", *k) for k in moved)
        gltf["bufferViews"].append({"buffer": 1, "byteOffset": len(extra), "byteLength": len(packed)})
        extra.extend(packed)
        gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "componentType": 5126,
                                  "count": len(moved), "type": "VEC3",
                                  "min": [min(k[i] for k in moved) for i in range(3)],
                                  "max": [max(k[i] for k in moved) for i in range(3)]})
        sampler["output"] = len(gltf["accessors"]) - 1
        samplers = [dict(x) for x in anim["samplers"]]
        samplers.append(sampler)
        channels = [dict(c) for c in anim["channels"]]
        channels[anim["channels"].index(channel)] = {"sampler": len(samplers) - 1, "target": dict(channel["target"])}
        gltf["animations"].append({"name": clip + "Forward", "samplers": samplers, "channels": channels})
    gltf["buffers"][1]["byteLength"] = len(extra)
    (fox_dir / "FoxRootMotion.bin").write_bytes(bytes(extra))
    (fox_dir / "FoxRootMotion.gltf").write_text(json.dumps(gltf))


def build_ktx2(ktx):
    gltf_path = SPONZA_DIR / "Sponza.gltf"
    gltf = json.loads(gltf_path.read_text())

    def image_of(info):
        return gltf["textures"][info["index"]]["source"]

    srgb = set()
    normals = set()
    for m in gltf.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr:
            srgb.add(image_of(pbr["baseColorTexture"]))
        if "emissiveTexture" in m:
            srgb.add(image_of(m["emissiveTexture"]))
        if "normalTexture" in m:
            normals.add(image_of(m["normalTexture"]))

    def encode(i):
        image = gltf["images"][i]
        src = SPONZA_DIR / image["uri"]
        dst = src.with_suffix(".ktx2")
        if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
            return dst.name
        is_srgb = i in srgb
        cmd = [ktx, "create", "--format", "R8G8B8A8_SRGB" if is_srgb else "R8G8B8A8_UNORM",
               "--assign-tf", "srgb" if is_srgb else "linear", "--generate-mipmap",
               "--encode", "uastc", "--uastc-quality", "2", "--zstd", "18"]
        if i not in normals:
            # Rate-distortion optimization: smaller files, little visible loss on color and
            # packed metallic-roughness data. Normal maps keep full UASTC quality.
            cmd += ["--uastc-rdo", "--uastc-rdo-l", "0.5"]
        subprocess.run(cmd + [str(src), str(dst)], check=True)
        return dst.name

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        names = list(pool.map(encode, range(len(gltf["images"]))))
    for image, name in zip(gltf["images"], names):
        image["uri"] = name
        image["mimeType"] = "image/ktx2"
    for tex in gltf["textures"]:
        tex.setdefault("extensions", {})["KHR_texture_basisu"] = {"source": tex.pop("source")}
    for key in ("extensionsUsed", "extensionsRequired"):
        exts = gltf.setdefault(key, [])
        if "KHR_texture_basisu" not in exts:
            exts.append("KHR_texture_basisu")
    out = SPONZA_DIR / "Sponza_ktx2.gltf"
    out.write_text(json.dumps(gltf, indent=1))
    print(f"wrote {out.relative_to(ROOT)} ({len(names)} KTX2 textures)")


def place_terrain_assets():
    """examples/terrain/assets/ gets the Fox (the walking character), if that game folder exists (gitignored there)."""
    game = ROOT / "examples/terrain"
    if not (game / "main.json").is_file():
        return
    dest = game / "assets" / FOX_DIR.name
    dest.mkdir(parents=True, exist_ok=True)
    for src in FOX_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    print("placed examples/terrain/assets/")


def write_prop_gltf(path, parts):
    """Writes a glTF with one mesh per part: (name, positions, normals, uvs, indices, material)."""
    buffer = bytearray()
    accessors, views, meshes, nodes, materials = [], [], [], [], []

    def add_view(data, target):
        while len(buffer) % 4:
            buffer.append(0)
        views.append({"buffer": 0, "byteOffset": len(buffer), "byteLength": len(data), "target": target})
        buffer.extend(data)
        return len(views) - 1

    for name, pos, nrm, uvs, idx, material in parts:
        base = len(accessors)
        lo = [min(p[i] for p in pos) for i in range(3)]
        hi = [max(p[i] for p in pos) for i in range(3)]
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *p) for p in pos), 34962),
                          "componentType": 5126, "count": len(pos), "type": "VEC3", "min": lo, "max": hi})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *n) for n in nrm), 34962),
                          "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<2f", *t) for t in uvs), 34962),
                          "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<H", i) for i in idx), 34963),
                          "componentType": 5123, "count": len(idx), "type": "SCALAR"})
        materials.append(material)
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": base, "NORMAL": base + 1,
                                                                    "TEXCOORD_0": base + 2},
                                                     "indices": base + 3, "material": len(materials) - 1}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    gltf = {"asset": {"version": "2.0", "generator": "tools/fetch_test_assets.py"},
            "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "materials": materials, "accessors": accessors, "bufferViews": views,
            "buffers": [{"byteLength": len(buffer),
                         "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(buffer)).decode()}]}
    path.write_text(json.dumps(gltf))


def box_part(name, half, center, material):
    pos, nrm, uvs, idx = [], [], [], []
    for axis in range(3):
        for sign in (1.0, -1.0):
            n = [0.0, 0.0, 0.0]
            n[axis] = sign
            u_axis, v_axis = [a for a in range(3) if a != axis]
            first = len(pos)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = sign * half[axis]
                p[u_axis] = du * half[u_axis] * (sign if axis != 1 else 1.0)
                p[v_axis] = dv * half[v_axis]
                pos.append([center[i] + p[i] for i in range(3)])
                nrm.append(n)
                uvs.append([(du + 1) * 0.5, (dv + 1) * 0.5])
            # Counter-clockwise seen from outside.
            a, b, c, d = first, first + 1, first + 2, first + 3
            e0 = [pos[b][i] - pos[a][i] for i in range(3)]
            e1 = [pos[c][i] - pos[a][i] for i in range(3)]
            cross = [e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]]
            if sum(cross[i] * n[i] for i in range(3)) > 0:
                idx += [a, b, c, a, c, d]
            else:
                idx += [a, c, b, a, d, c]
    return (name, pos, nrm, uvs, idx, material)


def cylinder_part(name, radius, y0, y1, segments, material, caps=True, bulge=0.0):
    pos, nrm, uvs, idx = [], [], [], []
    rings = 6
    for r in range(rings + 1):
        t = r / rings
        y = y0 + (y1 - y0) * t
        rad = radius * (1.0 + bulge * math.sin(math.pi * t))
        slope = -bulge * radius * math.pi * math.cos(math.pi * t) / (y1 - y0)
        for s in range(segments + 1):
            a = 2.0 * math.pi * s / segments
            pos.append([rad * math.cos(a), y, rad * math.sin(a)])
            ln = math.hypot(1.0, slope)
            nrm.append([math.cos(a) / ln, slope / ln, math.sin(a) / ln])
            uvs.append([s / segments, t])
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s
            b, c, d = a + 1, a + segments + 1, a + segments + 2
            idx += [a, c, b, b, c, d]
    if caps:
        for y, ny in ((y0, -1.0), (y1, 1.0)):
            centre = len(pos)
            pos.append([0.0, y, 0.0])
            nrm.append([0.0, ny, 0.0])
            uvs.append([0.5, 0.5])
            for s in range(segments + 1):
                a = 2.0 * math.pi * s / segments
                pos.append([radius * math.cos(a), y, radius * math.sin(a)])
                nrm.append([0.0, ny, 0.0])
                uvs.append([0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)])
            for s in range(segments):
                a, b = centre + 1 + s, centre + 2 + s
                idx += [centre, a, b] if ny < 0 else [centre, b, a]
    return (name, pos, nrm, uvs, idx, material)


def pbr(color, roughness, metallic=0.0):
    return {"pbrMetallicRoughness": {"baseColorFactor": color + [1.0], "roughnessFactor": roughness,
                                     "metallicFactor": metallic}}


def place_ocean_assets():
    """examples/ocean/assets/ gets the Fox and two generated props, if that game folder exists (gitignored there)."""
    game = ROOT / "examples/ocean"
    if not (game / "main.json").is_file():
        return
    dest = game / "assets" / FOX_DIR.name
    dest.mkdir(parents=True, exist_ok=True)
    for src in FOX_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    props = game / "assets" / "props"
    props.mkdir(parents=True, exist_ok=True)
    # A 1 m wooden crate: planks of two shades and darker edge battens.
    wood, dark = pbr([0.45, 0.28, 0.13], 0.8), pbr([0.24, 0.14, 0.07], 0.85)
    crate = [box_part("body", [0.47, 0.47, 0.47], [0, 0, 0], wood)]
    for a in (-1, 1):
        for b in (-1, 1):
            crate.append(box_part("edge_y", [0.05, 0.5, 0.05], [a * 0.46, 0, b * 0.46], dark))
            crate.append(box_part("edge_x", [0.5, 0.05, 0.05], [0, a * 0.46, b * 0.46], dark))
            crate.append(box_part("edge_z", [0.05, 0.05, 0.5], [a * 0.46, b * 0.46, 0], dark))
    write_prop_gltf(props / "crate.gltf", crate)
    # A barrel 1 m tall, 0.6 m across: painted staves, steel hoops.
    paint, steel = pbr([0.55, 0.09, 0.05], 0.55), pbr([0.35, 0.35, 0.36], 0.4, 1.0)
    barrel = [cylinder_part("staves", 0.3, -0.5, 0.5, 32, paint, caps=True, bulge=0.08)]
    for y in (-0.38, -0.12, 0.12, 0.38):
        r = 0.3 * (1.0 + 0.08 * math.sin(math.pi * (y + 0.5))) + 0.006
        barrel.append(cylinder_part("hoop", r, y - 0.025, y + 0.025, 32, steel, caps=False))
    write_prop_gltf(props / "barrel.gltf", barrel)
    print("placed examples/ocean/assets/ (Fox, generated crate and barrel)")


# ---- Phase 9c: generated trees (bark, needle and leaf textures painted here) -----------------

def write_png(path, width, height, pixels):
    """RGBA8 PNG from a bytearray of width * height * 4 bytes (no external libraries)."""
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * stride:(y + 1) * stride])

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


class Canvas:
    def __init__(self, width, height, fill=(0, 0, 0, 0)):
        self.w, self.h = width, height
        self.px = bytearray(bytes(fill) * (width * height))

    def blend(self, x, y, color, coverage):
        if x < 0 or y < 0 or x >= self.w or y >= self.h or coverage <= 0.0:
            return
        i = (y * self.w + x) * 4
        a = min(coverage, 1.0)
        for c in range(3):
            self.px[i + c] = int(self.px[i + c] * (1.0 - a) + color[c] * a) if self.px[i + 3] else int(color[c])
        self.px[i + 3] = max(self.px[i + 3], int(255 * a))

    def stroke(self, x0, y0, x1, y1, width, color0, color1=None):
        """A line of `width` pixels with soft edges, color fading from color0 to color1."""
        color1 = color1 or color0
        length = math.hypot(x1 - x0, y1 - y0)
        steps = max(int(length * 2), 1)
        r = width * 0.5
        for k in range(steps + 1):
            t = k / steps
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            col = [color0[c] + (color1[c] - color0[c]) * t for c in range(3)]
            rr = r * (1.0 - 0.6 * t)
            for py in range(int(y - rr - 1), int(y + rr + 2)):
                for qx in range(int(x - rr - 1), int(x + rr + 2)):
                    d = math.hypot(qx + 0.5 - x, py + 0.5 - y)
                    self.blend(qx, py, col, rr + 0.5 - d)

    def ellipse(self, cx, cy, a, b, angle, color, rib):
        ca, sa = math.cos(angle), math.sin(angle)
        ext = int(max(a, b)) + 2
        for py in range(int(cy) - ext, int(cy) + ext + 1):
            for qx in range(int(cx) - ext, int(cx) + ext + 1):
                dx, dy = qx + 0.5 - cx, py + 0.5 - cy
                u, v = dx * ca + dy * sa, -dx * sa + dy * ca
                # A leaf: pointed toward its tip (u = a), round at the base.
                taper = 1.0 - max(u / a, 0.0) ** 2 * 0.55
                e = (u / a) ** 2 + (v / (b * taper)) ** 2
                if e >= 1.0:
                    continue
                shade = 0.82 + 0.25 * (1.0 - e) - (0.18 if abs(v) < 0.9 and u > -a * 0.85 else 0.0) * rib
                col = [min(255, c * shade) for c in color]
                self.blend(qx, py, col, min((1.0 - e) * b * 0.9, 1.0))


def paint_bark(path, base, seed, width=256, height=512):
    rng = random.Random(seed)
    phases = [(rng.uniform(0, 6.283), rng.uniform(3, 11), rng.uniform(0.15, 0.4)) for _ in range(9)]
    cv = Canvas(width, height, (0, 0, 0, 255))
    for y in range(height):
        for x in range(width):
            u = x / width * 6.283
            ridge = sum(a * math.sin(u * f + p + 0.6 * math.sin(y / height * 6.283 * 3 + p)) for p, f, a in phases)
            crack = max(0.0, 1.0 - abs(math.sin(u * 7 + 0.8 * math.sin(y * 0.05))) * 6.0)
            v = 0.78 + 0.16 * ridge - 0.45 * crack + rng.uniform(-0.05, 0.05)
            i = (y * width + x) * 4
            for c in range(3):
                cv.px[i + c] = max(0, min(255, int(base[c] * v)))
    write_png(path, width, height, cv.px)


def paint_needles(path, seed, width=256, height=512):
    """A spruce/pine twig spray seen from above: the twig runs up the card (v), needles fan out."""
    rng = random.Random(seed)
    cv = Canvas(width, height)
    twig = (78, 56, 38)
    cx = width * 0.5
    twigs = [(cx, height * 0.98, cx + rng.uniform(-6, 6), height * 0.04, 5.0)]
    for _ in range(7):
        t = rng.uniform(0.2, 0.85)
        x0, y0 = cx, height * (0.98 - 0.94 * t)
        side = rng.choice((-1, 1))
        twigs.append((x0, y0, x0 + side * rng.uniform(50, 100), y0 - rng.uniform(60, 140), 2.5))
    for x0, y0, x1, y1, w in twigs:
        cv.stroke(x0, y0, x1, y1, w, twig)
    for x0, y0, x1, y1, w in twigs:
        length = math.hypot(x1 - x0, y1 - y0)
        n = int(length / 2.2)
        for k in range(n):
            t = (k + rng.random()) / n
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            ang = math.atan2(y1 - y0, x1 - x0)
            for side in (-1, 1):
                a = ang + side * rng.uniform(0.6, 1.1)
                nl = rng.uniform(16, 30) * (1.0 - 0.5 * t) * (1.4 if w > 3 else 1.0)
                g = rng.uniform(0.75, 1.15)
                cv.stroke(x, y, x + math.cos(a) * nl, y + math.sin(a) * nl, 2.4,
                          (34 * g, 58 * g, 30 * g), (62 * g, 92 * g, 44 * g))
    write_png(path, width, height, cv.px)


def paint_leaves(path, seed, size=512):
    """A cluster of broad leaves on small twigs."""
    rng = random.Random(seed)
    cv = Canvas(size, size)
    c = size * 0.5
    for _ in range(9):
        a = rng.uniform(0, 6.283)
        cv.stroke(c, c * 1.9, c + math.cos(a) * c * 0.7, c + math.sin(a) * c * 0.6, 3.0, (70, 52, 36))
    for _ in range(70):
        r = c * 0.78 * math.sqrt(rng.random())
        a = rng.uniform(0, 6.283)
        x, y = c + math.cos(a) * r, c + math.sin(a) * r * 0.9
        g = rng.uniform(0.8, 1.15)
        hue = rng.uniform(-1, 1)
        color = (min(255, (58 + 14 * hue) * g), min(255, 96 * g), min(255, (32 - 8 * hue) * g))
        cv.ellipse(x, y, rng.uniform(30, 46), rng.uniform(13, 19), rng.uniform(0, 6.283), color, 1.0)
    write_png(path, size, size, cv.px)


def write_textured_gltf(path, parts, materials, images):
    """glTF with one mesh per part (name, positions, normals, uvs, indices, material index), 32-bit indices,
    materials with texture indices into `images` (PNG files next to the glTF)."""
    buffer = bytearray()
    accessors, views, meshes, nodes = [], [], [], []

    def add_view(data, target):
        while len(buffer) % 4:
            buffer.append(0)
        views.append({"buffer": 0, "byteOffset": len(buffer), "byteLength": len(data), "target": target})
        buffer.extend(data)
        return len(views) - 1

    for name, pos, nrm, uvs, idx, material in parts:
        base = len(accessors)
        lo = [min(p[i] for p in pos) for i in range(3)]
        hi = [max(p[i] for p in pos) for i in range(3)]
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *p) for p in pos), 34962),
                          "componentType": 5126, "count": len(pos), "type": "VEC3", "min": lo, "max": hi})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *n) for n in nrm), 34962),
                          "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<2f", *t) for t in uvs), 34962),
                          "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<I", i) for i in idx), 34963),
                          "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": base, "NORMAL": base + 1,
                                                                    "TEXCOORD_0": base + 2},
                                                     "indices": base + 3, "material": material}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    (path.parent / (path.stem + ".bin")).write_bytes(bytes(buffer))
    gltf = {"asset": {"version": "2.0", "generator": "tools/fetch_test_assets.py"},
            "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "materials": materials, "accessors": accessors, "bufferViews": views,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
            "images": [{"uri": name} for name in images],
            "textures": [{"sampler": 0, "source": i} for i in range(len(images))],
            "buffers": [{"byteLength": len(buffer), "uri": path.stem + ".bin"}]}
    path.write_text(json.dumps(gltf))


def tapered_tube(points, radii, segments, v_scale):
    """A tube along `points` (list of (x, y, z)) with a radius per point; uv u around, v along (metres / v_scale)."""
    pos, nrm, uvs, idx = [], [], [], []
    v = 0.0
    for k, (p, r) in enumerate(zip(points, radii)):
        if k > 0:
            v += math.dist(points[k - 1], p) / v_scale
        nxt = points[min(k + 1, len(points) - 1)]
        prv = points[max(k - 1, 0)]
        t = [nxt[i] - prv[i] for i in range(3)]
        tl = math.sqrt(sum(c * c for c in t)) or 1.0
        t = [c / tl for c in t]
        ref = [0.0, 0.0, 1.0] if abs(t[1]) > 0.9 else [0.0, 1.0, 0.0]
        a = [t[1] * ref[2] - t[2] * ref[1], t[2] * ref[0] - t[0] * ref[2], t[0] * ref[1] - t[1] * ref[0]]
        al = math.sqrt(sum(c * c for c in a))
        a = [c / al for c in a]
        b = [t[1] * a[2] - t[2] * a[1], t[2] * a[0] - t[0] * a[2], t[0] * a[1] - t[1] * a[0]]
        for s in range(segments + 1):
            ang = 2.0 * math.pi * s / segments
            n = [math.cos(ang) * a[i] + math.sin(ang) * b[i] for i in range(3)]
            pos.append([p[i] + n[i] * r for i in range(3)])
            nrm.append(n)
            uvs.append([s / segments * 2.0, v])
    ring = segments + 1
    for k in range(len(points) - 1):
        for s in range(segments):
            a0 = k * ring + s
            b0, c0, d0 = a0 + 1, a0 + ring, a0 + ring + 1
            idx += [a0, b0, c0, c0, b0, d0]
    return pos, nrm, uvs, idx


def card(center_normal_origin, base, direction, side, length, width, out_pos, out_nrm, out_uvs, out_idx):
    """A quad from `base` along `direction` (unit) for `length`, `width` across along `side` (unit). Normals
    point away from `center_normal_origin` (round, crown-shaped shading instead of flat cards)."""
    first = len(out_pos)
    for v, u in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)):
        p = [base[i] + direction[i] * length * v + side[i] * width * (u - 0.5) for i in range(3)]
        n = [p[i] - center_normal_origin[i] for i in range(3)]
        n[1] += 0.35 * length
        nl = math.sqrt(sum(c * c for c in n)) or 1.0
        out_pos.append(p)
        out_nrm.append([c / nl for c in n])
        out_uvs.append([u, 1.0 - v])
    out_idx += [first, first + 1, first + 2, first + 2, first + 1, first + 3]


def normalize3(v):
    l = math.sqrt(sum(c * c for c in v)) or 1.0
    return [c / l for c in v]


def generate_pine(path, seed=3):
    rng = random.Random(seed)
    height = 15.0
    trunk_pts = [[0.0, y, 0.0] for y in [0.0, 1.0, 3.0, 6.0, 9.0, 12.0, height]]
    trunk_r = [0.34, 0.27, 0.23, 0.18, 0.13, 0.08, 0.02]
    trunk = tapered_tube(trunk_pts, trunk_r, 10, 2.0)
    pos, nrm, uvs, idx = [], [], [], []
    y = 2.4
    while y < height - 0.3:
        f = (y - 2.0) / (height - 2.0)
        length = 3.3 * (1.0 - f) ** 0.85 + 0.45
        count = 8 if f < 0.7 else 6
        yaw0 = rng.uniform(0, 6.283)
        for k in range(count):
            yaw = yaw0 + 6.283 * k / count + rng.uniform(-0.25, 0.25)
            droop = math.radians(rng.uniform(-28, -8) + 18 * f)
            d = normalize3([math.cos(yaw) * math.cos(droop), math.sin(droop), math.sin(yaw) * math.cos(droop)])
            horiz = normalize3([-math.sin(yaw), 0.0, math.cos(yaw)])
            up = normalize3([d[1] * horiz[2] - d[2] * horiz[1], d[2] * horiz[0] - d[0] * horiz[2],
                             d[0] * horiz[1] - d[1] * horiz[0]])
            base = [d[0] * 0.1, y, d[2] * 0.1]
            centre = [0.0, y - 0.6, 0.0]
            w = length * 0.75
            card(centre, base, d, horiz, length, w, pos, nrm, uvs, idx)
            card(centre, base, d, up, length * 0.95, w * 0.75, pos, nrm, uvs, idx)
        y += rng.uniform(0.34, 0.5)
    # The leader at the top.
    top = [0.0, height - 1.4, 0.0]
    for k in range(3):
        a = k * math.pi / 3
        card([0.0, height - 2.5, 0.0], top, [0.0, 1.0, 0.0], [math.cos(a), 0.0, math.sin(a)], 1.6, 0.8, pos, nrm, uvs, idx)
    materials = [
        {"name": "pine_bark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                        "roughnessFactor": 0.92}},
        {"name": "pine_needles", "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": True,
         "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.0, "roughnessFactor": 0.75}},
    ]
    parts = [("trunk",) + trunk + (0,), ("needles", pos, nrm, uvs, idx, 1)]
    paint_bark(path.parent / "pine_bark.png", (92, 70, 58), seed)
    paint_needles(path.parent / "pine_needles.png", seed)
    write_textured_gltf(path, parts, materials, ["pine_bark.png", "pine_needles.png"])


def generate_broadleaf(path, seed=5):
    rng = random.Random(seed)
    parts_pos, parts_nrm, parts_uvs, parts_idx = [], [], [], []
    wood = []
    trunk = tapered_tube([[0, 0, 0], [0.05, 1.5, 0.0], [0.1, 3.2, 0.05], [0.12, 4.4, 0.1]], [0.36, 0.3, 0.26, 0.22], 10, 2.0)
    wood.append(trunk)
    crown_c = [0.0, 7.6, 0.0]
    crown_r = [4.2, 3.3, 4.2]
    limbs = []
    for k in range(5):
        a = 6.283 * k / 5 + rng.uniform(-0.3, 0.3)
        tip = [math.cos(a) * rng.uniform(2.2, 3.0), rng.uniform(7.0, 8.8), math.sin(a) * rng.uniform(2.2, 3.0)]
        mid = [tip[0] * 0.45, 5.6, tip[2] * 0.45]
        limbs.append((a, tip))
        wood.append(tapered_tube([[0.1, 4.2, 0.1], mid, tip], [0.17, 0.11, 0.04], 7, 2.0))
    # Leaf clusters: denser toward the crown's surface.
    pos, nrm, uvs, idx = [], [], [], []
    for _ in range(240):
        while True:
            q = [rng.uniform(-1, 1) for _ in range(3)]
            r2 = sum(c * c for c in q)
            if 0.25 < r2 <= 1.0:
                break
        r = 0.55 + 0.45 * math.sqrt(r2)
        qn = normalize3(q)
        p = [crown_c[i] + qn[i] * r * crown_r[i] for i in range(3)]
        size = rng.uniform(1.4, 2.1)
        out = normalize3([qn[0], qn[1] * 0.6 + 0.3, qn[2]])
        side = normalize3([-out[2], 0.0, out[0]]) if abs(out[1]) < 0.95 else [1.0, 0.0, 0.0]
        upv = normalize3([out[1] * side[2] - out[2] * side[1], out[2] * side[0] - out[0] * side[2],
                          out[0] * side[1] - out[1] * side[0]])
        base = [p[i] - upv[i] * size * 0.5 for i in range(3)]
        card(crown_c, base, upv, side, size, size, pos, nrm, uvs, idx)
        base2 = [p[i] - out[i] * size * 0.5 for i in range(3)]
        card(crown_c, base2, out, side, size, size, pos, nrm, uvs, idx)
    # Merge the wood tubes into one part.
    wp, wn, wu, wi = [], [], [], []
    for tp, tn, tu, ti in wood:
        o = len(wp)
        wp += tp
        wn += tn
        wu += tu
        wi += [i + o for i in ti]
    materials = [
        {"name": "broadleaf_bark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                             "roughnessFactor": 0.9}},
        {"name": "broadleaf_leaves", "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": True,
         "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.0, "roughnessFactor": 0.65}},
    ]
    parts = [("wood", wp, wn, wu, wi, 0), ("leaves", pos, nrm, uvs, idx, 1)]
    paint_bark(path.parent / "broadleaf_bark.png", (118, 112, 100), seed)
    paint_leaves(path.parent / "broadleaf_leaves.png", seed)
    write_textured_gltf(path, parts, materials, ["broadleaf_bark.png", "broadleaf_leaves.png"])


def place_vegetation_assets():
    """examples/vegetation/assets/ gets the Fox, two generated trees and the Poly Haven rock and fern, if that game
    folder exists (gitignored there)."""
    game = ROOT / "examples/vegetation"
    if not (game / "main.json").is_file():
        return
    dest = game / "assets" / FOX_DIR.name
    dest.mkdir(parents=True, exist_ok=True)
    for src in FOX_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    for name, sub in (("boulder_01", "rocks"), ("fern_02", "plants")):
        src_dir = VEGETATION_DL / name
        out = game / "assets" / sub / name
        shutil.copytree(src_dir, out, dirs_exist_ok=True)
    trees = game / "assets" / "trees"
    trees.mkdir(parents=True, exist_ok=True)
    generate_pine(trees / "pine.gltf")
    generate_broadleaf(trees / "broadleaf.gltf")
    print("placed examples/vegetation/assets/ (Fox, generated pine and broadleaf trees, Poly Haven boulder and fern)")


def place_ui_assets():
    """examples/ui/assets/ (the game UI example) gets the vegetation example's valley assets (the Fox,
    the generated trees, the Poly Haven rock and fern), the Cinzel title font and the UI images
    painted by tools/paint_ui_icons.py, if that game folder exists (gitignored there)."""
    game = ROOT / "examples/ui"
    if not (game / "main.json").is_file():
        return
    dest = game / "assets" / FOX_DIR.name
    dest.mkdir(parents=True, exist_ok=True)
    for src in FOX_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    for name, sub in (("boulder_01", "rocks"), ("fern_02", "plants")):
        shutil.copytree(VEGETATION_DL / name, game / "assets" / sub / name, dirs_exist_ok=True)
    trees = game / "assets" / "trees"
    trees.mkdir(parents=True, exist_ok=True)
    generate_pine(trees / "pine.gltf")
    generate_broadleaf(trees / "broadleaf.gltf")
    fonts = game / "assets" / "fonts"
    fonts.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FONTS_DL / "Cinzel.ttf", fonts / "Cinzel.ttf")
    shutil.copy2(FONTS_DL / "Cinzel-OFL.txt", fonts / "Cinzel-OFL.txt")
    subprocess.run([sys.executable, "-I", str(ROOT / "tools/paint_ui_icons.py"), str(game / "assets" / "ui")], check=True)
    print("placed examples/ui/assets/ (valley assets, Cinzel font, painted UI images)")


# ---- Phase 9d: the fluid courtyard (generated meshes and textures) ----------------------------

def textured_box(name, half, center, material, tile):
    """A box whose texture coordinates are in metres / `tile` on every face (tiles do not stretch)."""
    _, pos, nrm, uvs, idx, _ = box_part(name, half, center, material)
    out = []
    for p, n in zip(pos, nrm):
        axis = max(range(3), key=lambda a: abs(n[a]))
        u_axis, v_axis = [a for a in range(3) if a != axis]
        out.append([p[u_axis] / tile, p[v_axis] / tile])
    return (name, pos, nrm, out, idx, material)


def sphere_part(name, radius, rings, segments, material):
    pos, nrm, uvs, idx = [], [], [], []
    for r in range(rings + 1):
        th = math.pi * r / rings
        for s in range(segments + 1):
            ph = 2.0 * math.pi * s / segments
            n = [math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)]
            pos.append([radius * c for c in n])
            nrm.append(n)
            uvs.append([s / segments, r / rings])
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s
            b, c, d = a + 1, a + segments + 1, a + segments + 2
            idx += [a, b, c, b, d, c]
    return (name, pos, nrm, uvs, idx, material)


def paint_tiles(path, size, tiles, base, variation, grout, grout_px, seed):
    """Square tiles with a per-tile tint, speckle and darker grout lines."""
    rnd = random.Random(seed)
    tint = [[rnd.uniform(-variation, variation) for _ in range(tiles)] for _ in range(tiles)]
    cell = size // tiles
    px = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            tx, ty = x // cell, y // cell
            gx, gy = x % cell, y % cell
            edge = min(gx, gy, cell - 1 - gx, cell - 1 - gy)
            speck = rnd.uniform(-0.035, 0.035)
            if edge < grout_px:
                col = grout
            else:
                k = 1.0 + tint[ty][tx] + speck
                col = [min(255, max(0, int(c * k))) for c in base]
            i = (y * size + x) * 4
            px[i:i + 4] = bytes([col[0], col[1], col[2], 255])
    write_png(path, size, size, px)


def place_fluid_assets():
    """examples/fluid/assets/ gets the generated courtyard, fountain, bucket and ball (gitignored there)."""
    game = ROOT / "examples/fluid"
    if not (game / "main.json").is_file():
        return
    dest = game / "assets"
    dest.mkdir(parents=True, exist_ok=True)
    paint_tiles(dest / "flagstones.png", 512, 4, [168, 158, 140], 0.12, [92, 86, 78], 5, 7)
    paint_tiles(dest / "mosaic.png", 512, 16, [96, 182, 196], 0.18, [228, 232, 226], 3, 11)
    paint_tiles(dest / "rim.png", 256, 2, [196, 188, 172], 0.06, [150, 142, 130], 3, 13)
    mats = [
        {"name": "flagstones", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                        "roughnessFactor": 0.85}},
        {"name": "mosaic", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.0,
                                                    "roughnessFactor": 0.35}},
        {"name": "rim", "pbrMetallicRoughness": {"baseColorTexture": {"index": 2}, "metallicFactor": 0.0,
                                                 "roughnessFactor": 0.7}},
    ]
    images = ["flagstones.png", "mosaic.png", "rim.png"]
    # Pool interior: x -1.5..1.5, z -1.2..1.2, floor at y -0.6; walls 0.25 thick up to y 0.3; the
    # courtyard floor (top at y 0) around it, 16 m across.
    ix, iz, floor, top, wall = 1.5, 1.2, -0.6, 0.3, 0.25
    parts = [
        textured_box("pool_floor", [ix, 0.1, iz], [0, floor - 0.1, 0], 1, 0.6),
        textured_box("wall_x+", [wall / 2, (top - floor) / 2, iz + wall], [ix + wall / 2, (top + floor) / 2, 0], 1, 0.6),
        textured_box("wall_x-", [wall / 2, (top - floor) / 2, iz + wall], [-ix - wall / 2, (top + floor) / 2, 0], 1, 0.6),
        textured_box("wall_z+", [ix, (top - floor) / 2, wall / 2], [0, (top + floor) / 2, iz + wall / 2], 1, 0.6),
        textured_box("wall_z-", [ix, (top - floor) / 2, wall / 2], [0, (top + floor) / 2, -iz - wall / 2], 1, 0.6),
    ]
    # Rim stones on top of the walls.
    ox, oz = ix + wall, iz + wall
    parts += [
        textured_box("rim_x+", [wall / 2 + 0.03, 0.04, oz + 0.03], [ix + wall / 2, top + 0.04, 0], 2, 0.5),
        textured_box("rim_x-", [wall / 2 + 0.03, 0.04, oz + 0.03], [-ix - wall / 2, top + 0.04, 0], 2, 0.5),
        textured_box("rim_z+", [ix, 0.04, wall / 2 + 0.03], [0, top + 0.04, iz + wall / 2], 2, 0.5),
        textured_box("rim_z-", [ix, 0.04, wall / 2 + 0.03], [0, top + 0.04, -iz - wall / 2], 2, 0.5),
    ]
    # Courtyard floor around the pool (four slabs leave the pool's hole).
    s = 20.0
    parts += [
        textured_box("court_n", [s, 0.1, (s - oz) / 2], [0, -0.1, oz + (s - oz) / 2], 0, 1.0),
        textured_box("court_s", [s, 0.1, (s - oz) / 2], [0, -0.1, -oz - (s - oz) / 2], 0, 1.0),
        textured_box("court_e", [(s - ox) / 2, 0.1, oz], [ox + (s - ox) / 2, -0.1, 0], 0, 1.0),
        textured_box("court_w", [(s - ox) / 2, 0.1, oz], [-ox - (s - ox) / 2, -0.1, 0], 0, 1.0),
    ]
    # Four columns at the courtyard's corners.
    for cx, cz in ((-4.5, -3.5), (4.5, -3.5), (-4.5, 3.5), (4.5, 3.5)):
        col = cylinder_part("column", 0.22, 0.0, 3.2, 24, 2, caps=True)
        col = (col[0], [[p[0] + cx, p[1], p[2] + cz] for p in col[1]], col[2], col[3], col[4], col[5])
        parts.append(col)
    write_textured_gltf(dest / "courtyard.gltf", parts, mats, images)
    # The fountain: a column in the pool's middle with a bowl-like cap (its own top at y 0.25).
    fountain = [cylinder_part("shaft", 0.1, -0.6, 0.15, 24, 0, caps=True),
                cylinder_part("cap", 0.17, 0.15, 0.25, 24, 0, caps=True)]
    rim_only = {"name": "rim", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                        "roughnessFactor": 0.7}}
    write_textured_gltf(dest / "fountain.gltf", fountain, [rim_only], ["rim.png"])
    # A wooden bucket, 0.6 x 0.5 x 0.6 m outside, open at the top, origin at its floor's centre.
    wood, band = pbr([0.42, 0.26, 0.12], 0.75), pbr([0.2, 0.2, 0.21], 0.45, 1.0)
    t = 0.04
    bucket = [box_part("floor", [0.3, t / 2, 0.3], [0, t / 2, 0], wood),
              box_part("side_x+", [t / 2, 0.25, 0.3], [0.3 - t / 2, 0.25, 0], wood),
              box_part("side_x-", [t / 2, 0.25, 0.3], [-0.3 + t / 2, 0.25, 0], wood),
              box_part("side_z+", [0.3 - t, 0.25, t / 2], [0, 0.25, 0.3 - t / 2], wood),
              box_part("side_z-", [0.3 - t, 0.25, t / 2], [0, 0.25, -0.3 + t / 2], wood),
              box_part("band", [0.305, 0.02, 0.305], [0, 0.42, 0], band)]
    write_prop_gltf(dest / "bucket.gltf", bucket)
    write_prop_gltf(dest / "ball.gltf", [sphere_part("ball", 0.15, 16, 32, pbr([0.75, 0.12, 0.08], 0.45))])
    print("placed examples/fluid/assets/ (generated courtyard, pool, fountain, bucket, ball)")


def place_destruction_assets():
    """examples/destruction/assets/ gets generated walls, pillars, a ground slab and a cannonball (gitignored there).
    Every destructible model is one box mesh with one textured material, origin at its centre."""
    game = ROOT / "examples/destruction"
    if not (game / "main.json").is_file():
        return
    dest = game / "assets"
    dest.mkdir(parents=True, exist_ok=True)
    paint_tiles(dest / "flagstones.png", 512, 4, [168, 158, 140], 0.12, [92, 86, 78], 5, 7)
    paint_tiles(dest / "bricks.png", 512, 8, [156, 92, 70], 0.16, [196, 188, 172], 4, 21)
    paint_tiles(dest / "stone.png", 256, 2, [150, 150, 146], 0.1, [110, 110, 106], 3, 23)

    def material(name, index, roughness):
        return {"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": index}, "metallicFactor": 0.0,
                                                       "roughnessFactor": roughness}}

    write_textured_gltf(dest / "ground.gltf", [textured_box("ground", [20, 0.1, 20], [0, -0.1, 0], 0, 1.0)],
                        [material("flagstones", 0, 0.85)], ["flagstones.png"])
    write_textured_gltf(dest / "wall.gltf", [textured_box("wall", [2.0, 1.25, 0.2], [0, 0, 0], 0, 0.5)],
                        [material("bricks", 0, 0.8)], ["bricks.png"])
    write_textured_gltf(dest / "pillar.gltf", [textured_box("pillar", [0.3, 1.5, 0.3], [0, 0, 0], 0, 0.5)],
                        [material("stone", 0, 0.7)], ["stone.png"])
    write_prop_gltf(dest / "cannonball.gltf", [sphere_part("cannonball", 0.2, 16, 32, pbr([0.12, 0.12, 0.13], 0.4, 0.9))])
    print("placed examples/destruction/assets/ (generated ground, wall, pillar, cannonball)")


def place_drone_assets():
    """examples/drone/ reuses the destruction arena (ground, wall, pillar), its sounds and the studio HDR
    (all gitignored there). Runs after place_destruction_assets() and generate_sounds.py."""
    game = ROOT / "examples/drone"
    src = ROOT / "examples/destruction/assets"
    if not (game / "main.json").is_file() or not (src / "wall.gltf").is_file():
        return
    arena = game / "assets/arena"
    arena.mkdir(parents=True, exist_ok=True)
    for name in ("ground", "wall", "pillar"):
        for ext in (".gltf", ".bin"):
            shutil.copy2(src / (name + ext), arena / (name + ext))
    for name in ("flagstones.png", "bricks.png", "stone.png"):
        shutil.copy2(src / name, arena / name)
    sounds = game / "assets/sounds"
    sounds.mkdir(parents=True, exist_ok=True)
    for name in ("impact.wav", "debris.wav", "wind_loop.wav"):
        if (src / "sounds" / name).is_file():
            shutil.copy2(src / "sounds" / name, sounds / name)
    hdr = ROOT / "examples/hello/assets/environment/studio_small_09_1k.hdr"
    if hdr.is_file():
        (game / "assets/environment").mkdir(parents=True, exist_ok=True)
        shutil.copy2(hdr, game / "assets/environment" / hdr.name)
    print("placed examples/drone/assets/ (arena pieces, sounds and studio HDR copied)")


# ---- examples/virtual_geometry (README "Virtual geometry") ----------------------------------------

def write_dense_gltf(path, name, positions, normals, uvs, indices, material):
    """Writes path (.gltf) and its .bin: one primitive with 32-bit indices. `positions`, `normals`
    are flat float lists (3 per vertex), `uvs` 2 per vertex, `indices` a flat list."""
    import array
    pos = array.array("f", positions)
    nrm = array.array("f", normals)
    uv = array.array("f", uvs)
    idx = array.array("I", indices)
    if sys.byteorder != "little":
        for a in (pos, nrm, uv, idx):
            a.byteswap()
    blobs = [pos.tobytes(), nrm.tobytes(), uv.tobytes(), idx.tobytes()]
    offsets, at = [], 0
    for b in blobs:
        offsets.append(at)
        at += len(b)
    n = len(positions) // 3
    lo = [min(positions[i::3]) for i in range(3)]
    hi = [max(positions[i::3]) for i in range(3)]
    views = [{"buffer": 0, "byteOffset": offsets[k], "byteLength": len(blobs[k]),
              "target": 34963 if k == 3 else 34962} for k in range(4)]
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3", "min": lo, "max": hi},
        {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": n, "type": "VEC2"},
        {"bufferView": 3, "componentType": 5125, "count": len(indices), "type": "SCALAR"},
    ]
    gltf = {"asset": {"version": "2.0", "generator": "tools/fetch_test_assets.py"},
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}],
            "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                                      "indices": 3, "material": 0}]}],
            "materials": [material], "accessors": accessors, "bufferViews": views,
            "buffers": [{"byteLength": at, "uri": path.stem + ".bin"}]}
    path.with_suffix(".bin").write_bytes(b"".join(blobs))
    path.write_text(json.dumps(gltf))


def smooth_normals(positions, indices):
    """Area-weighted vertex normals (flat lists)."""
    acc = [0.0] * len(positions)
    p = positions
    for t in range(0, len(indices), 3):
        a, b, c = indices[t] * 3, indices[t + 1] * 3, indices[t + 2] * 3
        ux, uy, uz = p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]
        vx, vy, vz = p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for v in (a, b, c):
            acc[v] += nx
            acc[v + 1] += ny
            acc[v + 2] += nz
    for v in range(0, len(acc), 3):
        x, y, z = acc[v], acc[v + 1], acc[v + 2]
        ln = math.sqrt(x * x + y * y + z * z) or 1.0
        acc[v], acc[v + 1], acc[v + 2] = x / ln, y / ln, z / ln
    return acc


def icosphere(levels):
    """Unit icosphere: (flat positions, flat indices), counter-clockwise from outside, welded."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    pos = []
    for v in verts:
        ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        pos += [v[0] / ln, v[1] / ln, v[2] / ln]
    tris = [0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
            3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1]
    for _ in range(levels):
        mid = {}
        stride = 1 << 32

        def midpoint(a, b):
            key = a * stride + b if a < b else b * stride + a
            m = mid.get(key)
            if m is None:
                x, y, z = pos[a * 3] + pos[b * 3], pos[a * 3 + 1] + pos[b * 3 + 1], pos[a * 3 + 2] + pos[b * 3 + 2]
                ln = math.sqrt(x * x + y * y + z * z)
                m = len(pos) // 3
                pos.extend((x / ln, y / ln, z / ln))
                mid[key] = m
            return m

        out = []
        for i in range(0, len(tris), 3):
            a, b, c = tris[i], tris[i + 1], tris[i + 2]
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            out += [a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca]
        tris = out
    return pos, tris


def dense_rock(levels, seed, stretch):
    """A boulder: an icosphere displaced by ridged sine waves (deterministic for `seed`)."""
    rng = random.Random(seed)
    pos, idx = icosphere(levels)
    waves = []
    for k in range(28):
        d = [rng.gauss(0, 1) for _ in range(3)]
        ln = math.sqrt(sum(c * c for c in d))
        freq = 1.6 * (1.55 ** (k % 9)) * rng.uniform(0.8, 1.25)
        waves.append((d[0] / ln * freq, d[1] / ln * freq, d[2] / ln * freq, rng.uniform(0, 6.283), 0.22 / freq ** 0.9))
    sx, sy, sz = stretch
    for v in range(0, len(pos), 3):
        x, y, z = pos[v], pos[v + 1], pos[v + 2]
        h = 0.0
        for kx, ky, kz, ph, amp in waves:
            h += amp * (0.5 - abs(math.sin(kx * x + ky * y + kz * z + ph)))
        r = 1.0 + h
        # Flatter bottom, so it sits on the ground.
        fy = y * r * sy
        if fy < -0.55 * sy:
            fy = -0.55 * sy + (fy + 0.55 * sy) * 0.25
        pos[v], pos[v + 1], pos[v + 2] = x * r * sx, fy, z * r * sz
    nrm = smooth_normals(pos, idx)
    uvs = []
    for v in range(0, len(pos), 3):
        uvs += [pos[v] * 0.5 + 0.5, pos[v + 2] * 0.5 + 0.5]
    return pos, nrm, uvs, idx


def dense_column(segments, rings, height, radius, flutes):
    """A fluted column with carved rings: a closed tube (welded around, capped), segments x rings."""
    pos, idx = [], []
    for r in range(rings + 1):
        t = r / rings
        y = height * t
        band = 0.04 * max(0.0, math.cos(t * math.pi * 14.0)) ** 8  # carved rings
        taper = 1.0 - 0.12 * t
        for s in range(segments):
            a = 2.0 * math.pi * s / segments
            flute = 0.05 * abs(math.sin(a * flutes * 0.5)) ** 0.6
            erosion = 0.008 * math.sin(a * 37.0 + y * 23.0) * math.sin(y * 11.0 + a * 5.0)
            rad = radius * (taper + band - flute + erosion)
            pos += [rad * math.cos(a), y, rad * math.sin(a)]
    for r in range(rings):
        for s in range(segments):
            a = r * segments + s
            b = r * segments + (s + 1) % segments
            c, d = a + segments, b + segments
            idx += [a, c, b, b, c, d]
    for y, ring, up in ((0.0, 0, False), (height, rings, True)):
        centre = len(pos) // 3
        pos += [0.0, y, 0.0]
        for s in range(segments):
            a = ring * segments + s
            b = ring * segments + (s + 1) % segments
            idx += [centre, b, a] if up else [centre, a, b]
    nrm = smooth_normals(pos, idx)
    uvs = []
    for v in range(0, len(pos), 3):
        uvs += [math.atan2(pos[v + 2], pos[v]) / 6.2832 + 0.5, pos[v + 1] / height]
    return pos, nrm, uvs, idx


def place_virtual_geometry_assets():
    """examples/virtual_geometry/assets/ gets dense generated meshes (gitignored there): three boulders of
    about 330k triangles, a 1.3M-triangle hero rock, a fluted column of about 1M and a flat ground tile."""
    game = ROOT / "examples/virtual_geometry"
    if not (game / "main.json").is_file():
        return
    dest = game / "assets"
    dest.mkdir(parents=True, exist_ok=True)
    rock = pbr([0.42, 0.39, 0.35], 0.85)
    for name, levels, seed, stretch, color in (
            ("rock_a", 7, 11, (1.0, 0.8, 1.1), [0.42, 0.39, 0.35]),
            ("rock_b", 7, 23, (1.3, 0.6, 0.9), [0.36, 0.35, 0.33]),
            ("rock_c", 7, 37, (0.9, 1.1, 0.9), [0.47, 0.42, 0.36]),
            ("rock_hero", 8, 5, (1.2, 0.85, 1.0), [0.40, 0.37, 0.33])):
        path = dest / (name + ".gltf")
        if path.is_file():
            continue
        p, n, t, i = dense_rock(levels, seed, stretch)
        rock = pbr(color, 0.85)
        rock["name"] = name
        write_dense_gltf(path, name, p, n, t, i, rock)
        print(f"  generated {path.relative_to(ROOT)} ({len(i) // 3} triangles)")
    path = dest / "column.gltf"
    if not path.is_file():
        p, n, t, i = dense_column(1024, 480, 6.0, 0.45, 20)
        material = pbr([0.78, 0.74, 0.66], 0.6)
        material["name"] = "marble"
        write_dense_gltf(path, "column", p, n, t, i, material)
        print(f"  generated {path.relative_to(ROOT)} ({len(i) // 3} triangles)")
    write_prop_gltf(dest / "ground.gltf", [box_part("ground", [200, 0.1, 200], [0, -0.1, 0], pbr([0.30, 0.28, 0.24], 0.95))])
    print("placed examples/virtual_geometry/assets/ (generated dense rocks and column, ground)")


def place_scan_cove_assets():
    """examples/scan_cove/assets/scans/ gets the four Poly Haven coastal scans (gitignored there)."""
    game = ROOT / "examples/scan_cove"
    if not (game / "main.json").is_file():
        return

    def copy_if_changed(src, dst):
        if pathlib.Path(dst).is_file() and pathlib.Path(dst).stat().st_size == pathlib.Path(src).stat().st_size:
            return dst
        return shutil.copy2(src, dst)

    for name in SCAN_MODELS:
        shutil.copytree(SCAN_DL / name, game / "assets" / "scans" / name, dirs_exist_ok=True,
                        copy_function=copy_if_changed)
    print("placed examples/scan_cove/assets/scans/ (Poly Haven coastal cliff, rocks and coastline scans)")


def place_lake_assets():
    """examples/lake/assets/ gets the generated pine, the Poly Haven boulder, and what the game's own tools make
    (heightmap, road, props), if that game folder exists (gitignored there). The sounds come from
    generate_sounds.py (run before this)."""
    game = ROOT / "examples/lake"
    if not (game / "main.json").is_file():
        return
    trees = game / "assets" / "trees"
    trees.mkdir(parents=True, exist_ok=True)
    generate_pine(trees / "pine.gltf")
    shutil.copytree(VEGETATION_DL / "boulder_01", game / "assets" / "rocks" / "boulder_01", dirs_exist_ok=True)
    for tool in ("make_valley.py", "make_props.py"):
        subprocess.run([sys.executable, "-I", str(game / "tools" / tool)], check=True)
    print("placed examples/lake/assets/ (generated valley heightmap, road and props, pine, Poly Haven boulder)")


def print_bake_reminder():
    """Examples whose scenes have a `lightmaps` component need a bake after fetching (baked/ is not stored)."""
    names = sorted(g.parent.parent.name for g in (ROOT / "examples").glob("*/scenes/*.json")
                   if '"lightmaps"' in g.read_text(encoding="utf-8", errors="replace"))
    names = sorted(set(names))
    if names:
        print("\nReminder: these examples have a `lightmaps` component; bake after fetching (see docs/making-a-simulation.md, "
              "\"Baked lighting\"):")
        for name in names:
            print(f"  engine examples/{name} --bake-lighting")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ktx", help="path to the KTX-Software `ktx` CLI; builds the KTX2 Sponza variant")
    args = ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for line in pool.map(fetch, FILES):
            print(line)
    if args.ktx:
        build_ktx2(args.ktx)
    place_collector_assets()
    place_effects_assets()
    place_animation_assets()
    place_terrain_assets()
    place_ocean_assets()
    place_vegetation_assets()
    place_ui_assets()
    place_fluid_assets()
    place_destruction_assets()
    # Sound effects and music for the examples (synthesized, nothing downloaded).
    subprocess.run([sys.executable, "-I", str(ROOT / "tools/generate_sounds.py")], check=True)
    place_drone_assets()
    place_virtual_geometry_assets()
    place_scan_cove_assets()
    place_lake_assets()
    print_bake_reminder()
    return 0


if __name__ == "__main__":
    sys.exit(main())
