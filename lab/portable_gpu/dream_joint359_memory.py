"""Rebuild one advisory study from its original, jointly authenticated records."""

import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_deadline_pressure as initial
from . import dream_dense349_memory as prior
from . import dream_group_record as paired
from . import dream_joint_archive as archive
from . import dream_joint_pressure as pressure
from . import dream_joint_study as live
from . import dream_joint_tail_risk as position
from . import dream_offline_record as journal
from . import dream_sparse_learning as learn
from . import dream_sparse_tail as tail
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "6000f6d71f54c7debd75c95617897b6ce7d51d42205cf0f0e41d0493b66c1c7e"
NAME = "joint359"
FROM = "dense349"
PREDECESSOR = "lesson349.json"
PRIOR_TRIAL = "attest346.json"
TRIAL = "attest356.json"
MODULES = (
    "joint359_memory",
    "joint_tail_risk",
    "joint_study",
    "joint_archive",
    "joint_pressure",
    "sparse_study",
    "sparse_learning",
    "recall",
    "group_record",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "attest352.json": "17d81f82c0333d67f0951e43ffc0d42ebb71ef0c22b2c334a69f64522ccc180d",
    "attest356.json": "7774f37afb8485211e4ff3fa2a01deaaf71a65da8baf1ad976547aabb888e7fd",
    "attest357.json": "998c214dd1f2aec2402d2f4829def1867cee0f36d781920f7a0680498f24b17c",
    "attest358.json": "e74edf3b339bd3e0d50e411a332cfccf5fb5de75501aeeacc6a1ca9c30d33c7c",
    "audit358.py": "2fd526ca9e4dac7c5b39de10017717776f1e5004f172b8e2c722f0e7acd6f1f3",
    "boundary350-checked.json": "1451dd1711576cb799ba5830b57e8ee75e98edb7d37c004ec47f751e17c62226",
    "boundary350-checked.monitor": "7eff99e8d8f059898df17446b9f661607eb17fb88d4c1210bdb76e35e1310dd8",
    "boundary350-release.json": "50db4457951785e9ee279283c37f6fdd98b4c8e74f0d6545b2f71194df34cf69",
    "boundary350-release.monitor": "ef8de4e8e690967f370b79d606e01adbdb386aa3efa546a6e1ec8820dcd329eb",
    "build350-checked.json": "77b2afdfb6c6cb98729295745265d424c9d032f06a5cd1351c1925914326cdbc",
    "build350-checked.monitor": "083e33ea77e4e0e946c7752173c0c5e68b6631a7c9b53e363c83191e04868ed3",
    "build350-release.json": "b737d5714f1cd0cae866b2464e371c2842d7c2d85b8a26e9637b6e67f099be44",
    "build350-release.monitor": "ab1919f922210718db4eda34002f7064a24ef68fef0dc0e07b7eb563d8d82f6b",
    "build350.py": "cb6e4399d343b2b7a09769193f8f078f7cce395378c2b1bc4b4183a32d604305",
    "build354-checked.json": "5ea8e388679b0f1bb0c22282ba2eed139a620ca54c0c66e8b9786e2af68228b5",
    "build354-checked.monitor": "69432d3d19553fa9b7a26c00903bd509e81faa0363c28346346854f2532f91da",
    "build354-release.json": "27b11db71f353d3ce59f362df423fc08b455df9fdf7f4e456cacb3436e758bef",
    "build354-release.monitor": "a29a7f5580963e82c4f4188842823dbb9f21cb530149adbdede4bc7ef93eef12",
    "build354.py": "ba8c3d26af0c848a813d507f06f2fb1d182f63d30436295cbeeefbf916e48582",
    "correction357.json": "8506745b295ab86b5363b995a8ef111acc49c2d3b71cb69b63e9682c4805b805",
    "deadlines351.json": "8c7cd8f30c0afbfac52ab46a0b4f539cecbde06446180c2de86422712defec98",
    "decode351.json": "733ef9f7ab41f52ba73d79b70e2d85169d3d6c0bb095ff7a171c2eea919dc8e1",
    "effects356.z": "d08b9056690c2f9ff8207a2239a73b44c4db276e370318efecf490758709d5b5",
    "fault350.py": "d3091ab61d0164a36a7be1b610bbf43f2dcbed6bff20f36523cadc72b3277bc2",
    "fault351.json": "4aea82c72561edc33b4b93f3fdb6c4befd934a8f360594d1ee2506ea4218154f",
    "finish352.sh": "faebf350fa70954237561e66d5b0fc89f5fac81b38744b0821e77a45c5ae01c9",
    "finish355.sh": "946764e3bdf441bd852126129125a96cbbf8a0cb1044a4c01d52b0bd43c05f0f",
    "forecast353.json": "29681a9f4dd3ffd42a73dadb1d75b8defcf81b57b524991ea3fe15cd7283073c",
    "freeze352.json": "d085bf631005a826caca6bb61a819c1b9506d471f8ed669bd917f664784db558",
    "freeze352.py": "8ca548088ef3c02dcb8bfbd80eee2a76e7e34e30ca88f7f292df680e0f471f3f",
    "freeze355.json": "b8e24e55ca9fc23e127ffe8f249c004064cfd134797942166b83cd8161ae4569",
    "freeze355.py": "db7dccaa587e8d83b804f915e9d0ed3f890b1179ea3055326bb5d32dbed2a73b",
    "freeze359.json": "1d4a28d1280fe80538cadd93db3fd4d2831d7cf459f75be22ad8c84d3c9fb8c3",
    "gate350.py": "b220e31f7dabcd800a17531001ced2b14eb6f38ddf0f97f292f3e7fabd755416",
    "gate352.py": "6a42ca9dff6bc1f54539006bd3365b0ea799a903c59142fed1ef8aff18b1c372",
    "gate355.py": "33f9d2b151674370d4d237a2c921058262384fc2e545e1ebe865f898e4e25eb7",
    "initial357.py": "350009a89d5da527b4d03b98b74eb85fde411dcb1b313cdd3593ecb0f518bf40",
    "launch350.py": "058099caf227eb5bfcdd90346188a632e2019c05d4bcb2bd611467745d534092",
    "launch352.py": "d6c70e91ac281bbd995c38ac6f9ace3f6f1f57446702b8a4afd7350af3eba02f",
    "launch355.py": "648bfdf025c09b00fc238c1b81728539e0cdb00dbba9c17fb53b57d8be416dca",
    "lesson349.json": "ecb4c44ea7a3e23a546058b80c916f6419bf607b998cafe70b6725a18870b1f8",
    "limits357.z": "e7c3d87f02d64d29dca6e682b31192c8f08830d460b423def450f3235352b58a",
    "monitor352.z": "3d9eb4200cf8b54b9782f83b0041b7ee3d00a1ea85ce57a575c583d9e4b73a16",
    "monitor355.z": "afeb036d1da2a26738646f0e5b1c1224e86cbd0c5105ca1a77087efd062052cc",
    "mutate352.json": "f845256763bbf1a96b01bfd00add8de0a9aa949d7df6504ccb48173adf437824",
    "mutate352.py": "ebfaa3748d3ad64341a4bf688d137586d008bb161793fd0dbd0ff09c7db94f82",
    "mutate356.json": "5743b8238bac76996908d7fd02f92b78a518b0413341fdb5c625658b81e969e8",
    "mutate356.py": "f33d1ad31e164850e1787af999b35b75a12e48992f48f28cf7492d89d289b39e",
    "origin351-checked.json": "e6ba903a0273723ddc5bdc63435a05edc3d7be9eeaf96ff346305f2d758f05cc",
    "origin351-checked.monitor": "14e6a7d7b022dd5144f7a717bb422ddb9dfbc3dd88b6e4ae783390abad9163bf",
    "origin351-release.json": "96411de57e8861de16c6551fd39e9ac656aca5f8005a079e44c7b0306ddce8b6",
    "origin351-release.monitor": "41773c85cbe794061cf76904747c2213eedd96fcf5967ab9480540cb7567c1ba",
    "origin351.py": "e22d9da636a1a2e047938c5adb3eb470a25fcfeb9e28ce3fdcc30a135c4ffb1c",
    "paths358.z": "0e6bb707d7598097e5feb9b1b8b40c36ccad1a41d0034ef7cac8b829927e2895",
    "plan350.json": "a71c29df914fe4f3784dccd35bb6204d300f8333ce0bbc43499d64b20004989c",
    "plan350.py": "b22e5812ba368aacba6051196f3206d43ee6a0c1139fe36a14a7d0aa7d7774ca",
    "plan352.json": "1eb7713d6d415813baad93f8d0ea2fb15209da4630bd00ab5fac9b69d18e0876",
    "plan352.py": "68b956022f22c18de46f988a13f68cbc08f554102615dd951f00167d5dff5834",
    "plan355.json": "222a0c8250c075427fd202cb611057713065b0fefc551d953c3456968725b625",
    "plan355.py": "d32487ffee95dbb302ec23cd0beeb1eccdcd0cd9419eba90be298d083e6a735c",
    "plan358.json": "a6fe22636b44afccb8bbc749ce3836fe4a7023dc4b905600d1a443a7798a7069",
    "position359.json": "ed9b9a05bd01da52333e6343df96599fcebe2c8f272b8cdd269ac0f96b014777",
    "position359.py": "ae09577fb8ad77655e31594c868a09f344bceef739c037557c9e3b08843009ca",
    "pre350.md": "a570d945784509cdbfb95cb9b7715290aa902dcd943df3e849d82a931979a92d",
    "pre351.md": "a221124fdb780e812c3105262a154a8f4160a2c8eb5288b918f2b203dfe88780",
    "pre352.md": "feef48b033e3394c1c0486defacf1ffeeb70c54d3608838e7e0707dd25f283a6",
    "pre355.md": "8a204691babc4cdd10ca4a1ae6363570ffaa878b7f4a5cf9c42e517d35082813",
    "pre356.md": "e4f62c12aa73e398432ea2ccae4a590afc2405d90cf1d63b4751a87d38567ac9",
    "pre358.md": "ecf9d92a4bb44be0ffa6fec9a43e47dcb25d0158bc60dcb64fc4e10a719653d2",
    "prepare350.py": "1ca0374d5da0be704fb34ed4d6e3535143858a27bfbedd1f5d0287f4a90f5989",
    "prepare354.py": "2ff28341327b780cc938c2db196af4f1d5a5cb85a081b1bd4680b6a46a049895",
    "pressure351.json": "0e316399c24fa6752aaf8b1c4d634b20d44d31ca9bd04c7485aa99ec0f0d3b99",
    "pressure357.py": "2e0757a717edff756b85d463175410b0539d35e3c5d16c07c863f35f10c918c6",
    "probe353.py": "bf4fed83f2e53d4afaf7684853df14dfb112d11058c37691e364b42edae0e9b0",
    "programs340.json": "2403e77058845f718887627137e29739f60c0422d532635c9f19968c3451c84e",
    "programs350.json": "ba6df1213802be1b8d7724f19d36f0f0d1cddb145a3a79b76ce2cd93ad978b44",
    "qualified352.json": "e22777523e6848de72dc4d81d1e33f1c30f0bfee464df946c2f3ff53afddeb96",
    "qualified355.json": "97a16d4e03b8e199edd278c230173d6d20eef20fea56a619a9de6db420535292",
    "receipts352.json": "40d343c7754d51cee78b1eecde1a71f86de1d6d1f668265a6124a58c0807d51c",
    "receipts355.json": "2d23d540647060d2d9f8ded4dabd7cfd4348a2a98d93e02236698432fa7d6474",
    "receipts358.json": "ca96724525dbeedf65760b63dfdcad3198eb4c96317203b0c8d3bbf0377b71f8",
    "record350.py": "60eb5b1956c435a2476285aeb8d3632ae5d320bbfff7cb65e241e14defda7a25",
    "record352.py": "ee80851012067027b7ee106238150fcc32010a06b7fc59b349e01dc9dfd1ff9d",
    "record354.py": "080c5fc654b73117bfd60861d8690678bc2971106d0872fe5caa8009d6067cd1",
    "record_fault350.py": "fe71e901b528a043b9289dd54beb579f5cf6058f870645db7018d9c13ac9a96d",
    "record_origin351.py": "f7f2625de75d30442cf564c1caa27529969171a0c64964b4bba22a27be0de811",
    "regression357.log": "7ac7006471f0f8a88602c03f64589b3b688a1a272b9da71c8c148dfa37badd35",
    "repaired357.log": "0b4cc3cea940374d63f06285df3c4dd7a77864e1e5af280e0be0f982ffb9f9aa",
    "report351.py": "b66058153cd6beb61b2318392bc090acca8933c8d1e691c607f3f406aa0661a4",
    "restored350.json": "f081d8295c149d66225cf2bee565d77a78a841f97b26fb80548f8fac92ced6a4",
    "route343.json": "f7343a857fb5954d8cf97a4da5efa3362fab7663b3cc401da1746ac08c6e7a6a",
    "route353.json": "01670e6e689c418354c2b8e068625412a2d219f8a1cc8192c5b51b655b734adc",
    "score352.py": "f1b603a9ad8db9f9ef305d8def10bf862d95db669239d2d64f46c89b13ff01ef",
    "score356.py": "f6cac851df4adb601565a11050d389eab9ef1ae95e0dda4dde8133cbeb1b85ba",
    "scores342.json": "5995f7acde8ad318255fc74441c53c32e7ad1532626c84eec51291d5abd28b3e",
    "series346.json": "b4a603ee01991d7c7a884547b17bc3e8e3c37a54aafe2b956fd55d390c9b4c4a",
    "series352.json": "232c4c27cde943bc43308f731faac35a4f1b2e05bb4508e4e40dddc179f86bb0",
    "series356.z": "e80711fe87627c3bcd17e3dd5d4b450b461bee6b5d050f9783e239e8fce0e969",
    "slack351.py": "61ae917be5303bb0755039ea2be3b5b1aa818d9e424140b8ac89142777e25cd6",
    "source350.json": "7e3a53196525cfe7d8bb425e384d01568aa8d32416c355ede087d756bd9eb2f6",
    "source354.json": "8f211766dd3f7c5fd7a9f76737f02a9c0c1a2cb4460c1ec5014075d5b71b5914",
    "stage350.py": "600a01d95e19868c3cd766b53e24125ad57973783402e2f96a568af51805df8c",
    "staged350.json": "958078865e8d864d22dfb0dafd72ee76f3952c7ebc571f861b44ad77a004891a",
    "staged354.json": "d4104c897c28c8fb42fda71d7361979be97ff8f26fdf71afd32385a16338ac48",
    "state358.json": "5889d3e9d199d6ba139f1ad873f31b71dc9de987a5a209bd26049f7990b99196",
    "time352.sh": "e2cadbf91b770a95a9250e20fd7ed09434a4cae15cf4e5d1c210a53b5f59ba9d",
    "time355.sh": "73eca537d76fd466a4b1279609e74256f9c18a6b03f92241213f3c48ddd17145",
    "wave336-timed-0.z": "0ab656b63262a31c77ee40efd0c1d32f8ddc076d22a397dea13d65a70922e699",
    "wave336-timed-1.z": "4fdbf51657c6094ebca56a441e13e546c1982f2be06ccc6ee9aabe838d4d0270",
    "wave336-timed-2.z": "6a08c895718a2796bbba3605d08795cf930cbbc5952ff426fedbd28ea7971561",
    "wave336-timed-3.z": "8fe99268dad0bbeefadffbd19cb02b7135f9205326e78e34b4494400c49f94eb",
    "wave336-timed-4.z": "132b54a9e3b8e778e1dc7d3ea7c8205619a583453a18d71ea509d59eeea23f43",
    "wave340-stock-0.z": "effa9e98e2030d36347ca551f05181d7d6b97fd9e31b707519cb53c6eb851543",
    "wave340-stock-1.z": "8a541b5892f0d313f5ace98e603593fa05faeaaa6c3437762abd9937718ec146",
    "wave342-stock-0.z": "502108ba719e9a42c69e6cd83c84fa190633079232f4bfc6df7b4aeff87be69a",
    "wave342-stock-1.z": "862328a690b38d333a6301de68ae1e0ef4ef5e561a5c0c927b2f1e3ad4699f99",
    "wave345-stock-0.z": "5988cfc791607dc3aa1f0dc9e02eb71b9f9153539d82b6274e7df20f627f1a84",
    "wave345-stock-1.z": "8a3266b662761194e19ac50c92ca2cddc2651d8d040535c01d9f27bdc7bfdb72",
    "wave345-stock-2.z": "47e17a9b066b6033244d7727fb5bfdb60b8c9cf948e5690b202c1ae2d1431d8d",
    "wave345-stock-3.z": "90d53090507a5969a449bc06e07d2dc7c407af3a8144a2bf6b409d354af091eb",
    "wave345-stock-4.z": "553147bcccc15f59d33712050351a9c2ef9ea9f1eb9f4b73a586834c98c9a9b2",
    "wave345-stock-5.z": "ee367e5d92183b432f179260b94682660573719b3c7ae75d1202f2243638a3cf",
    "wave345-timed-0.z": "49096cafe283d0126f2f4bf5b20b6c038795ff067451450d26fb9fbf2d716c11",
    "wave345-timed-1.z": "4e6d89c79a7183b95cde0ccf0652b0a7d517fe745cb75836c3e42f947378bd1e",
    "wave345-timed-10.z": "0cdd14ee05e5fbd8dd4f8b67a092b411b4bf18194959dcdb8659763a43c79ac7",
    "wave345-timed-11.z": "ef3ec95e4ebdda8898b2fde1f16f704cfff433d1b950f0c813383e1547bc30f2",
    "wave345-timed-12.z": "c747ef125275349577b4e947e6cdd416128ca6a236c6c2c3b7d15190a6e7c356",
    "wave345-timed-13.z": "16f57ecae42241e7ef41cb982bb43a9427ead58e5cbb614243f60d6c8d58b8ba",
    "wave345-timed-14.z": "7d959f5a31df6fa953f3bd082e47b15b9bc1f5722f6dfd7021ba85e38268c8d3",
    "wave345-timed-15.z": "c73ce6d835a13f243dd0d88e52cfe5062afd852b725636958858e96f2d566f00",
    "wave345-timed-16.z": "7bbc8a31615ff273dce4a48b5f43bcd94e8c22904126eff145ca421c005319d8",
    "wave345-timed-17.z": "1ac5782fd3cfde0831ed2d69dac316dbaeed47f4d4077b6d594a7361aa29a8a3",
    "wave345-timed-2.z": "5977e513b2319205e917119bfb96bd0db02c3ae1473a4171afda11cdaf0536bd",
    "wave345-timed-3.z": "7bc5edfdd09517fa21f81b12e424b7829352dd17283571861eb3168499a7b5f2",
    "wave345-timed-4.z": "539cb0f1305c5ff3773dab781fbac137a4f2cf58afeacc1c1f2b12ef0cfd8c06",
    "wave345-timed-5.z": "4b6b62256562908fa00979beaba704c0642e827b7a48d1727883d248dcc7be75",
    "wave345-timed-6.z": "4f7fd90c8cd8ef342761cf823ad2965d97e121597486eb675954584c02497ceb",
    "wave345-timed-7.z": "c4eeceab43181d706eb9fbe7cc7d11fcc2c1946155deca6ff25dd3885b67192d",
    "wave345-timed-8.z": "cf384ef799094f39044b34fc639106da356638403bb3845cdb18867bf1e90f19",
    "wave345-timed-9.z": "6356e475d4b205bc37ff24172d8879206b421398355f4e6c6ae9707d0816aede",
    "wave348-stock-0.z": "c7a563b4f78a1fb2f83e925d37a2efbb0766f20aa06e0d36ff7b59e90acea024",
    "wave348-stock-1.z": "c03ee7b88a2ba34b5c6fdbc0ad95ffb16b6de5f0761efd386fff7f9484c679d2",
    "wave348-stock-2.z": "28f086dbc325d6f5f18cee7f917bd1f878aa1e568654ce37d539f69c3213ffe1",
    "wave348-stock-3.z": "f3f6ec3ff8dc6dc13952e7680d9180e39ec068f6482ddeac246285179f5a3342",
    "wave350-checked-0-start.json": "62973e36c09639b2eb3e8b5135196bf2234e2545d7b6b9787f57e7f34bd3b6bf",
    "wave350-checked-0.monitor": "0de9230b8d8a0e8f0a921c2369f4fec421308b5ab37742c4cf63cd1864e49761",
    "wave350-checked-0.stderr": "e3cba07b2a4b4c9e01d152ed4a861efc35fbba5c86ba2a6a60633f825ef6b83e",
    "wave350-stock-0-end.json": "f5773e601d3c386902b2161ba1afefd865d3443f6d8f4e411025cd8ad7b7d7bd",
    "wave350-stock-0-start.json": "bba67f0eea1dba48f77798516223aa4b9a767c1677c34cb1c52487f62319a0f9",
    "wave350-stock-0.monitor": "a51c6a4f77624563e7974ba3fde448e7930682ccd45b89dc5c722f47f34849f6",
    "wave350-stock-0.stderr": "76c3f8bbc1de4198968764eede0e5c84fa9916a3cc865c7fdd261d7361f0408c",
    "wave350-stock-0.z": "f7a7671c7e7c77fb6ede0020daa23e9f2b3e195c2280924753a096166cfedbee",
    "wave352-checked-0.z": "3915e9ba629b68066bdd6a56d4299ed978b6b1d1918bd6511da1a37bf4ce50e3",
    "wave352-checked-1.z": "1df08b55eacc08aa06bd9e943b7ff331d97621b7438c370afbd2136c54a60663",
    "wave352-exact-0.z": "2ae8134c77eafd93000b1f7449b9d492f9399ac9175d550f7644cdd40fb27fcc",
    "wave352-exact-1.z": "93c69b7f099c579768da193f5c52a1525690bf0167ff9c84c3416f01d207950b",
    "wave352-parent-0.z": "3d842da0bb364331e1149889707da204cd1a386ca2a6479843c73cf90ba212ea",
    "wave352-parent-1.z": "a5a0a854717fcf49f2eb10082a2531a9bc6e7336b98c719c387bc840deb11b53",
    "wave352-stock-0.z": "91f03328354c13a029412c444ca276826f6c832273d79fd85db38083ab06ba79",
    "wave352-stock-1.z": "56bc5ed476033185930355586f767c4568fd5eb2895dd35b218d283af20708a7",
    "wave352-timed-0.z": "16c94677e99538fd7c14011b32ce710ef85c9bd99da14961b10294436c009e22",
    "wave352-timed-1.z": "a45ebff937529e370b98bd7cbe0817044b3c040cf7c9b379fbf91fa9589c0b86",
    "wave355-checked-0.z": "38ef44ef6f2ca5f3a29690acc802af7b70bc2bbe3764593d455b61a46f5be6c0",
    "wave355-checked-1.z": "767e41230ecd37096913576098e0ab29d67cdcc647d86d653aa79b41c0901e35",
    "wave355-checked-2.z": "63276a3125fc37f5e7be3bbb6f7661908761baaefeaf1a0b55f39ba5b82bda1c",
    "wave355-checked-3.z": "d6bc3680421592cc763996d4357caaab428e422b9ba0b6ce87c685c95407b87a",
    "wave355-checked-4.z": "8784a3895d31ac2b8b4e458a591280fddc14c030e46b6eaac1b839fcc70217d9",
    "wave355-checked-5.z": "a9da013e0d08bfafbff621548c04e0b74bae1928255a7ac07d18c0e353d5f3c2",
    "wave355-exact-0.z": "2880e7b225affc44e0b890f0a54a638a45bef8229f65002efe353f4bba593971",
    "wave355-exact-1.z": "d0bf18a77454b66cced4152183e2550a800898dfecc8fad5a6cd5d43eb1fdb88",
    "wave355-exact-2.z": "d623cc3a6567b49f88f88bdf8820b3567717f45a95c1e41bd239f4509f39eee0",
    "wave355-exact-3.z": "397ca065c2f1ba1ba006acc62972915f4bb62dba9a193930970cfbb1d5beb7f5",
    "wave355-exact-4.z": "6c709fce350366d3742b28806ee49d1d08634052a2d306961bee6715d53b2e4d",
    "wave355-exact-5.z": "79c21c0ec61abf54763e571a290d68eaf4b553733db05f1c220d2101ebc9b091",
    "wave355-parent-0.z": "492505ec10c64d3cb55c1c6d4b2626eedcec478e00058dfecf93c7954b4e817d",
    "wave355-parent-1.z": "6f7c646d13223666cdde25cb0c02a2b37e0b014398fad3bad7407178b0440a4f",
    "wave355-parent-2.z": "8115b23c2251d056b82e64e3ca1625bd12ebda6870a9a860d315deaf92f1bca1",
    "wave355-parent-3.z": "3bf53309668154ad111df69d0e69ce28eb5c8b462330dc3dc7a93057f749944a",
    "wave355-parent-4.z": "6752054d03da19bdc4a0847705330a3f1d9d0662bdda070d940a528e6b9e67d7",
    "wave355-parent-5.z": "5b1a5c86f1d1028ea458f65b91caabd1cb44ca440bb1fffc9e0e6070ee0480c9",
    "wave355-stock-0.z": "2922116c0bc7b71873eedb27908b399c23f02d860a409217454b1929633986ca",
    "wave355-stock-1.z": "43b3c68853a91d01821e6595eee03d4a2f4fb7cfd78127933b928b81f45f26ef",
    "wave355-stock-2.z": "4f2a218bf6b6e2c5f543d0757bc7ea7cf686458e5aafc375b2712c75499a4c27",
    "wave355-stock-3.z": "c8cc0bedf70726bc629317a675ff6e8643e8adb93ac8e26a23d28cd03c1d055d",
    "wave355-stock-4.z": "eef4da079c131633261deefd95beae791c750aaabe646d1d65855fc1df41b906",
    "wave355-stock-5.z": "2befa02e96529e5678cb156001ef28300e529a5f410c036a94f40e53e0ad6733",
    "wave355-timed-0.z": "474ca04a6f5ee492014e65e917346b1ba5613e183109dc7963d2edf3feda40a9",
    "wave355-timed-1.z": "ec07d375e2f79fcb9dac6da04385b5fb6c4d7313b2ac40e4e696a331076c0aee",
    "wave355-timed-10.z": "34900cba06a82bd8cadd357d8908a55d9fda454a0dfdc57c1067e770233f26c0",
    "wave355-timed-11.z": "621043e31b4364017d41ce3f3aad06561f8fba78014d0b283e066a307918b477",
    "wave355-timed-12.z": "5d784a4d658dc87a4b454c7a2e2091faf9d626b2a674fcea7ae4504b8722a8a7",
    "wave355-timed-13.z": "dbe1e4a6219a25be4cc735fa521a056a39a3d3f69a972036dafac0fac302bc65",
    "wave355-timed-14.z": "2c13bb898f225a86b20de654e43ee6f4d5bed5669f03ea4efff0e4831eb84457",
    "wave355-timed-15.z": "067ffdc65a34b27be10c15bddadfc782e3ad1cb48a44fb7b7b12b07c58d489ed",
    "wave355-timed-16.z": "1dbfdf51a023c68329a29ce862bcdf5605f86b1e1c748463cc154910a4ff2fe5",
    "wave355-timed-17.z": "a61c48851a9ff0ba565c3a2d7de8edf159624ffd91062d406cf84b4ede155c60",
    "wave355-timed-2.z": "84bf19823c94380c957324a8761be6d0bf17ba68cfd4e592c3b21cf973bf7387",
    "wave355-timed-3.z": "1ef69530d95b0ca298a9dfe894f17f9abf0df94ee2647ffdfab4e0a003b90eb8",
    "wave355-timed-4.z": "5688bc796f2b63c7738c82788b7f498f627222f23a404cdf5b174057b64ef768",
    "wave355-timed-5.z": "dcdac77c79c7fdef03928c1e3d855a191d09cd958c1a0e6c9c198092a5f811ec",
    "wave355-timed-6.z": "b088bf83fafa24b77851663bb4d5d83bf0a93222083a09fda179691fc440bd68",
    "wave355-timed-7.z": "b7767dd17cb1bd527970231897979ce97734800a60db4780e8e4697dab2c41aa",
    "wave355-timed-8.z": "91d421a5b00b059cb90bd3495cc61f282ee53f3c19e5133e29af1184eeb587ff",
    "wave355-timed-9.z": "db5be5c61a4621ae55585fffb1ea4cbaa4cad9ba030facfca22a56f644d309dd",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/trial_policy.py": "d48eb4e43f6ad5bff9f131026eb703b2168f997a8307c3ed5626821398f63b83",
    "lab/portable_gpu/dream_address329_memory.py": "b1fe11b01f2a254bb1776e4520eb38a27931adae47af3b294af848c1c4617c5d",
    "lab/portable_gpu/dream_ancestors333.py": "5d7393b17a0b9aade5bc27fe133b17deb7a98fa356df68a32512a9b75d54407f",
    "lab/portable_gpu/dream_census336.py": "1d665967cfc755442a4591ae15325b83795710f2d2535540c52f247008c43d43",
    "lab/portable_gpu/dream_census336_worker.py": "c8745c4006b1b4189f48108ee991c95dd9e75d93eff6011186e46d7e4e0613da",
    "lab/portable_gpu/dream_census337.py": "ca09e101fae3270aee6b42a0d31a0777243fe95ca54d73d3da40ab3d1b6d10bf",
    "lab/portable_gpu/dream_census337_archive.py": "06993b040cec5f92da4daa3d5c84581da66abcc8f742b54ed0132d73a92413ff",
    "lab/portable_gpu/dream_census337_check.py": "03401b5e99a4028415b58c6cc8d6d94bc13d547250d0d68b7ef7ecf048816047",
    "lab/portable_gpu/dream_census338.py": "a78cc5a28b389e24fa3809d9bf649e791f08bb527c1515bb2b89233a55f9a980",
    "lab/portable_gpu/dream_census339_memory.py": "125f87f591e5c98cd8003377242d77f17321756162db029b05a1e15f53346c7a",
    "lab/portable_gpu/dream_cold_archive.py": "2884e0a901722edb08f482eb594942edda33247133cde519d8d28884accc2496",
    "lab/portable_gpu/dream_deadline_pressure.py": "8c57453ffaf052773126b2d54165408264825a6905299cea350382c32749ecea",
    "lab/portable_gpu/dream_dense349_memory.py": "fa19279b9463e2f025b9bd88c2bac573cc019f3655fbbfc92fa9ee8c76463ef1",
    "lab/portable_gpu/dream_dense_archive.py": "87abb475690ce2a9f5ff83c5de4bcdc04fa216be0299fae382696edc4361366b",
    "lab/portable_gpu/dream_dense_bound.py": "f815e582d5ac1c230120dc02f30ac74f1a8d2ffffc607f60efe9313739f1980b",
    "lab/portable_gpu/dream_dense_correction.py": "3e839dc4dd8bc439cb770e40d6ed8d652fdb30c713a5cbb6a6abdc8580a37b3c",
    "lab/portable_gpu/dream_dense_cpu.py": "fddefaf8771d6c7701c66f6448b7484e7d02d037d58794819a7d634391452e72",
    "lab/portable_gpu/dream_dense_forward.py": "32e92bf75b6dd5fa040905d9cef4c8546798247149ec4bd95360a869485369a5",
    "lab/portable_gpu/dream_dense_ir.py": "a42e13a93ca612ef6f6baff52b15175c547bbd74382f34b50cda279889fb6c39",
    "lab/portable_gpu/dream_dense_learning.py": "08c00f3473be1dbb435bfb6c5332aeb4977ce0a228b2edbe8bcd213dd7f62340",
    "lab/portable_gpu/dream_dense_live.py": "e1194500243e630060f430ca4f7c5a00ae7e32881d7d645b580da411b5475b3e",
    "lab/portable_gpu/dream_dense_live_archive.py": "a54af8100859298f58d345ec10847cbf77a253a70ee3e5914a11acf5eadde46d",
    "lab/portable_gpu/dream_dense_live_study.py": "fe1304875c068431aea602f3c40cf7e0423c9b93eac6f771815d4474d07aafd9",
    "lab/portable_gpu/dream_dense_live_verify.py": "72459e59052949cc63aa1a965fb8a68025083f8617ae31c9b8d480bdfaa30058",
    "lab/portable_gpu/dream_dense_progress.py": "fca9074dcdd14edba3af38178dfa4be0eb036919b50926dbae84ed59f7e1f4ee",
    "lab/portable_gpu/dream_dense_residual.py": "d60d0250e1bc19e777c8e7981d13576a82c5aab023aec72091b62afd1ab0f95a",
    "lab/portable_gpu/dream_dense_route.py": "f9fdec96a54a97037685aa9c4f2ce19172f7925dfd14d119c4b632839c909aee",
    "lab/portable_gpu/dream_dense_study.py": "2fb28520e65d98bc564c9bea149a0459a11c96d4c4eeb3e74b9286dc942b24c4",
    "lab/portable_gpu/dream_dense_tournament.py": "87b9f569970bfe9ebd57cebb09e8e2fcaaa50ef8f8af25c2a26243c1a17f6334",
    "lab/portable_gpu/dream_dense_unseen.py": "f1aa383fc798ec44b5863a2182df4c3041115b5f9a889b263f680c1952f1cc8c",
    "lab/portable_gpu/dream_dense_unseen_archive.py": "49b2356d2a52792011ec8eee53e5d167299bb8af3efb1735ec8c055bd249aa77",
    "lab/portable_gpu/dream_dense_verify.py": "4c7eadb3acc856a54c2900d6ff9819d7f9b6b39388732a9bae547ab84e805b10",
    "lab/portable_gpu/dream_dense_williams.py": "b8473c10a6415d73ffed70dbbcb1fb8a2396769d2563bbb739671463e5165e21",
    "lab/portable_gpu/dream_dense_worker.py": "b67fb0e0d381fa99fa3edb091a2dfcb7be0e41c2d9cc72d8fc486b2caff45522",
    "lab/portable_gpu/dream_envelope334.py": "9a0b12935ef0fcb1de0e7bd9e29510682e91d9f9aa520385d92fb6b9c65b6262",
    "lab/portable_gpu/dream_expert110_profile.py": "4830bad0292b8e0abfdd3cec161aea7dcb51a3e7d480a3facc3c7ac8c45d365d",
    "lab/portable_gpu/dream_expert110_split.py": "099e0b53807e0788e08f89476498dd0ee92d084b5cfe699d8de82e950eba726c",
    "lab/portable_gpu/dream_expert110_worker.py": "cc44d4c55f9dbf8fcbc3d44c66f234368020e4f070dc16565a40f32b9944982a",
    "lab/portable_gpu/dream_expert111_build.py": "a42a739a56fc6b9bba071651526680e2ea5747ce2e9d5503b53b8b6908f0d6c1",
    "lab/portable_gpu/dream_expert111_codegen.py": "23886a935671faa56eb77e402288c6b85e1292e7ad1fffbc8319c8b1b9e78fdc",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
    "lab/portable_gpu/dream_inner105_profile.py": "d3c1d02eaecef13ee6348093406212e1dcc2c7107dd6b8d00d9ec5c45feeedc4",
    "lab/portable_gpu/dream_inner105_sandbox.py": "f57fc6b9664c29e6d40ce1989f4cf1fbac41251ad6bd910184b59b1bb42fe946",
    "lab/portable_gpu/dream_inner105_trial.py": "6a7ab91ad98921067c5c61e0e687ba771ddf33b26af7211b613debfc0a0a4f00",
    "lab/portable_gpu/dream_joint_archive.py": "571034d90ca44170768ae7f5c8ce665fd6f8cad32f3f5756e3ee51ae6e303dbe",
    "lab/portable_gpu/dream_joint_cpu.py": "afda99b45fd4766348c1ba6dce9ecf1670516f83196d8a9a6d7562e5d42d50f8",
    "lab/portable_gpu/dream_joint_forecast.py": "977384d2c5ed9017eb062fec51f94d1c10879d162877501e18574d8d9f9107c3",
    "lab/portable_gpu/dream_joint_pressure.py": "384c028ea0a9216021f6b2f0cd186c2de49a5ec74ce0094daefd3b7c7d7fbd8e",
    "lab/portable_gpu/dream_joint_study.py": "20518e25a65df68efe509e560c951d185219a9aa36bf187a2241885b72faf264",
    "lab/portable_gpu/dream_joint_tail_risk.py": "4a6453a994a5e50c1c74262a6bbb7f022ce7579fee93f51a1443d08a18a17d04",
    "lab/portable_gpu/dream_joint_verify.py": "97ccc0b78c71ef52a1c6add6d54e1a6b17e28f4cc6071e6cf15df0b928d23ff0",
    "lab/portable_gpu/dream_joint_worker.py": "e2c025298e2837065a3001563f0b3517382db343debeeb10e990ec218b9ec6be",
    "lab/portable_gpu/dream_native_cpu.py": "009ef0e9e48626208aafc93d53ca5a24cf526268f8f9898301a2c1915e75a3de",
    "lab/portable_gpu/dream_packed308.py": "123c3778a165a44dec7b757ebce8f6ed97b63eae06c88d66719e37ed30859198",
    "lab/portable_gpu/dream_reap115.py": "4744903939918a0414335b27bca7c62046eb0f89177a1f4c1d57c4bf1f8a0f2a",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
    "lab/portable_gpu/dream_serving330.py": "44fb9b71615c1851a500fb79cfb43a71921551553b3af4de0c09410644f1255e",
    "lab/portable_gpu/dream_serving330_worker.py": "6292a95d21ab32cd8440c63b45e16e09ac9827864d61c1d0d10e26ca94c0711d",
    "lab/portable_gpu/dream_serving331.py": "cbce5fa7b705851861a1fce7ce98219bb0fe81cbb49531c453ef3e08933fef9b",
    "lab/portable_gpu/dream_serving331_check.py": "3f259d2c9017c90a483b1a9143c38f0b1d168d459828d280801499b852abc3c8",
    "lab/portable_gpu/dream_serving332.py": "30adf59d8faaea66219fac8113f79fd5287d5184a5da382093db459a4a003a4a",
    "lab/portable_gpu/dream_serving335_memory.py": "b8cd3215cbb8b09a6a037ab6ce87bc1ce4beb109cfc4e5e0a8812e005f7d8e08",
    "lab/portable_gpu/dream_spans315.py": "5df022401023150f31e51c119a1e929bba37eedf847207cb3e11ff3b1289be38",
    "lab/portable_gpu/dream_sparse_archive.py": "cd4c6f331ec310dc3f198345072161bd1bb9955aa939f9fe05fa74e20ba2e4d1",
    "lab/portable_gpu/dream_sparse_cpu.py": "77fce6c8af9bc2cae59e32dd6fb22a34a5eba1a771c8899b595bf5ca8355a669",
    "lab/portable_gpu/dream_sparse_diagnose.py": "6a14f30237c3c647a3ff7a20c97b7a53ac688ee5addecfbda92cb9ded9576a9a",
    "lab/portable_gpu/dream_sparse_fault.py": "e26e3708ac10bbc310c5ca750e058ac4241d4c5e4bbce608dfc526ca659c740d",
    "lab/portable_gpu/dream_sparse_ir.py": "f7142a7732320d87a8cdb4003156ac964a56fc5805fc9bceb8c562ecf099b24d",
    "lab/portable_gpu/dream_sparse_learning.py": "8419681feee7dd42ea577e916815c4c1217666cdfafea5dbe453678f351c953e",
    "lab/portable_gpu/dream_sparse_origin.py": "c6d0ed000e9a88054068e5145e0419aa31a29103c863f302c1f185ccb3aecf05",
    "lab/portable_gpu/dream_sparse_ready.py": "f81268f32c8912106005807cc302e8d5820c34ef25854208b57214f1bd9cace7",
    "lab/portable_gpu/dream_sparse_study.py": "1a82cab1f7888565c61f8201231c3f588e4e87e01a3e29e6e68d5e83b5434c1b",
    "lab/portable_gpu/dream_sparse_tail.py": "e7ea2c3006b4254e2a1c09519521e6064236edeeccc5d188742f43940538c17a",
    "lab/portable_gpu/dream_sparse_valid.py": "f26956819b35c67c4f0dfdd1c87c9108de3838044edc6a6dc4e1c4c99034179b",
    "lab/portable_gpu/dream_sparse_verify.py": "84219d9504cba6ef1065c1b865643d778c9ffd4894b41a0495efbfa4719882be",
    "lab/portable_gpu/dream_sparse_worker.py": "a513e8351759e749e24c25bfe96a8d9e866d9db153d02919793dbf0fb16dbb7e",
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_census337.py": "950e42a1da869617652ae0e3c7005237ea3c70563811ff13e5488f416d7e4cfe",
    "tests/engine/test_dream_dense_bound.py": "8401b9e6b369e1a2935e26f276ce17e797fb133ce8d089fda9bfab4c19d81b46",
    "tests/engine/test_dream_dense_live.py": "c41bf49e414034a30f3f98ba529529da2df64c1c4f8f882d93a949b6df341c4d",
    "tests/engine/test_dream_dense_williams.py": "c0128fed098d3f2b2ab28f5075a66c163b4a00ddf165aa03010b9345b272674c",
    "tests/engine/test_dream_joint_cpu.py": "d9dcb3a22a0bc0bacfac3cb6cc82b237705d61450833ac234f62bbd0258777ef",
    "tests/engine/test_dream_joint_floor.py": "fdc77f8ab899687ca0ca81cdb454ad8772932c5903c21b126b21be1bcc34a550",
    "tests/engine/test_dream_joint_tail_risk.py": "76ed583fc1105603590f43d651416543197216e255af124ae73fb91948e3f14e",
    "tests/engine/test_dream_serving331.py": "9234d91053dc13a456dd8903ef201f4f21d03829f90534bdee4425155f469555",
    "tests/engine/test_dream_sparse.py": "78fb47d576c509125be782c22f3a45ae7a3d9947f72b3d1de36ae1d3eac688d0",
    "tests/engine/test_dream_sparse_learning.py": "f37be12d4453a74311bc846d825ece9f035dc3823be1c73b05321897a02bb978",
    "tests/engine/test_dream_sparse_pressure.py": "4ca7f5d779c3530cac1483246e737b331bb6b93df76064a22e060fcfe3fd1be6",
    "tests/engine/test_trial_policy.py": "4d16f4470163e6c4e4fb1d2512ea939181a5bd5c6493db2bcf250841722b0c77",
}
load = archive.load
same = archive.same


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def frozen(raw):
    isolated = load(raw, "freeze352")
    joint = load(raw, "freeze355")
    lab = Path(__file__).parent
    training = load(raw, "plan358")
    stamp = load(raw, "receipts358")
    need(
        PINS["freeze352.json"]
        == "d085bf631005a826caca6bb61a819c1b9506d471f8ed669bd917f664784db558"
        and PINS["freeze355.json"]
        == "b8e24e55ca9fc23e127ffe8f249c004064cfd134797942166b83cd8161ae4569"
        and PINS["plan358.json"]
        == stamp["plan"]
        == "a6fe22636b44afccb8bbc749ce3836fe4a7023dc4b905600d1a443a7798a7069"
        and PINS["audit358.py"] == training["audit"]
        and PINS["plan352.json"] == isolated["design"]
        and load(raw, "plan352")["stamp"]
        < isolated["stamp"]
        < load(raw, "qualified352")["stamp"]
        < load(raw, "plan355")["stamp"]
        < joint["stamp"]
        < load(raw, "qualified355")["stamp"]
        < training["stamp"]
        < stamp["start_ns"]
        < stamp["end_ns"]
        and stamp["n_labels"] == 192
        and not training["qualified"],
        "changed prospective design",
    )
    extra = load(raw, "freeze359")
    need(
        PINS["freeze359.json"]
        == "1d4a28d1280fe80538cadd93db3fd4d2831d7cf459f75be22ad8c84d3c9fb8c3"
        and extra["decision"] is False,
        "changed explanatory protocol",
    )
    same(
        extra["hashes"],
        {
            k.rsplit("/", 1)[-1]: dig
            for k, dig in (PINS | OTHER).items()
            if k
            in {
                "position359.py",
                "lab/portable_gpu/dream_joint_tail_risk.py",
                "tests/engine/test_dream_joint_tail_risk.py",
            }
        },
    )
    same(training["inputs"], learn.SOURCES)
    for k, digest in isolated["score"].items():
        need(
            digest == sha((lab / k).read_bytes() if k.startswith("dream_") else raw[k]),
            "changed screen",
        )
    for k, digest in joint["binding"].items():
        need(digest == PINS[k], "changed joint estimator")
    # The prespecified sensitivity verifier rejected a valid conditional
    # zero. Its original bytes are pinned separately. Both implementations
    # compute the same minima. Only the consistency check changed.
    key = "lab/portable_gpu/dream_joint_pressure.py"
    fix = load(raw, "correction357")
    old = raw["initial357.py"]
    current = Path(pressure.__file__).read_bytes()
    need(
        joint["source"][key] == PINS["initial357.py"] == fix["original"] == sha(old)
        and OTHER[key]
        == sha(current)
        == fix["corrected"]
        == "384c028ea0a9216021f6b2f0cd186c2de49a5ec74ce0094daefd3b7c7d7fbd8e"
        and fix["threshold_changes"] == fix["additional_runs"] == 0
        and old.partition(b'        route = "either"')[0]
        == current.partition(b'        route = "either"')[0]
        and old.partition(b'        "inconsistent sensitivity",')[2]
        == current.partition(b'        "inconsistent sensitivity",')[2]
        and b"1 failed, 4 passed" in raw["regression357.log"]
        and b"11 passed" in raw["repaired357.log"],
        "invalid conditional floor correction",
    )
    same(
        fix["original_results"],
        {f: PINS[f] for f in ("attest356.json", "effects356.z", "series356.z")},
    )
    planned = OTHER | {key: fix["original"]}
    need(
        all(planned[k] == v for k, v in joint["source"].items())
        and all(OTHER[k] == v for k, v in training["source"].items()),
        "changed supporting modules",
    )
    need(
        PINS["account347.json"] == prior.PINS["account347.json"],
        "different budget receipt",
    )
    need(
        len(load(raw, "account347")["sweeps"]) == 2
        and all(
            v["verified_shutdown"]
            and not v["launch"]
            and not v["account"]["launch_authorized"]
            and v["account"]["safe_cents"] == v["account"]["current_usd_h"] == 0
            for v in load(raw, "account347")["sweeps"]
        ),
        "invalid resource history",
    )


def audit(raw):
    counts = []
    for item, n in (("mutate352", 518), ("mutate356", 1369)):
        note = load(raw, item)
        need(
            note["observed"] == sum(note["rejected"].values()) == n
            and not note["adopt"],
            "missing mutation",
        )
        counts.append(n)
    return sum(counts)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    frozen(raw)
    restored = load(raw, "restored350")
    need(
        restored["identity"]
        and restored["lesson"] == PARENT
        and not restored["launch"]
        and restored["entries"] == 357
        and restored["artifacts"] == 1562
        and restored["count"] == 195
        and parent["report"]["program"] == 3,
        "unknown dense predecessor",
    )
    same(tail.diagnose(raw), load(raw, "decode351"))
    original, deadlines = initial.analyze(raw, load(raw, "series346"))
    same(original, load(raw, "pressure351"))
    same(deadlines, load(raw, "deadlines351"))
    report, series, effects = live.score(raw)
    same(report, load(raw, "attest356"))
    same(position.diagnose(report, series), load(raw, "position359"))
    same(series, archive.unpack(raw["series356.z"]))
    same(effects, archive.unpack(raw["effects356.z"]))
    ceiling, limits = pressure.diagnose(raw, series)
    same(ceiling, load(raw, "attest357"))
    same(limits, archive.unpack(raw["limits357.z"]))
    need(
        all(
            ceiling["views"][group][k]["missed"] + item[k]["passed"] == item[k]["n"]
            for group, item in report["views"].items()
            for k in live.CONTROLS
        ),
        "missing veto",
    )
    # Give the learner only cold, matched, isolated measurements.
    contexts, table = learn.verified(raw)
    decisions, models, paths = learn.compare(contexts, table)
    same(decisions, load(raw, "attest358"))
    same(models, load(raw, "state358"))
    same(paths, archive.unpack(raw["paths358.z"]))
    isolated = load(raw, "attest352")
    need(
        decisions["measured_ns"] == isolated["physical"]["measured_wall_ns"],
        "different acquisition clock",
    )
    return (
        parent,
        load(raw, "fault351"),
        isolated,
        load(raw, "route353"),
        report,
        ceiling,
        decisions,
        audit(raw),
    )


def diagnose(results):
    parent, invalid, matrix, route, report, ceiling, decisions, rejected = results
    stats = report["views"]["all"]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_cpu_isolated_experts_and_four_block_cold_greedy",
        "episodes": [
            {
                "design": invalid["protocol"],
                "observation": invalid["failure"],
                "evidence": PINS["fault351.json"],
                "intervention": invalid["trigger"],
                "scope": invalid["scope"],
                "consequence": "exclude_every_timing_before_ranking",
                "labels": invalid["timing_labels"],
            },
            {
                "design": matrix["protocol"],
                "observed_target": "down_q5_k_small_groups",
                "hypothesis": "reuse_decoded_expert_weights_across_activations",
                "intervention": "one_or_four_decodes_with_two_integer_contractions",
                "ablation": "reuse_dot_high_bit_and_interactions",
                "evidence": PINS["series352.json"],
                "observed": matrix["domains"],
                "contrast": PINS["attest352.json"],
                "ranking": PINS["route353.json"],
            },
            {
                "design": report["protocol"],
                "hypothesis": "independent_dense_and_sparse_savings_add",
                "intervention": route,
                "ablation": "disabled_dense_sparse_matched_shadow",
                "expected_and_actual_55": report["forecasts"],
                "failures": stats["off"]["misses"],
                "control_positions": PINS["position359.json"],
                "observed_by_slot_and_order": PINS["series356.z"],
                "contrasts": PINS["effects356.z"],
                "floor_correction": PINS["correction357.json"],
                "sensitivity_only": PINS["limits357.z"],
                "evidence": PINS["attest356.json"],
            },
            {
                "design": PINS["plan358.json"],
                "hypothesis": "load_forecasts_reduce_acquisition_regret",
                "intervention": "outer_family_exclusion_nested_strategy_selection",
                "ablation": "remove_load_history_or_information_bonus",
                "training": PINS["series352.json"],
                "state": PINS["state358.json"],
                "decisions": PINS["paths358.z"],
                "comparison": PINS["attest358.json"],
                "verdict": decisions["decision"],
                "no_training_on_holdout": True,
            },
        ],
        "report": {
            "target": "dense_and_expert_down",
            "binaries": archive.RECEIPTS,
            "identity": parent["report"]["identity"],
            "orders": 2,
            "controls": 2,
            "route": route,
            "checked": report["preflight"]["checked"],
            "resource": {
                "invalid_known_ns": invalid["cost_ns_excluding_failed_process"],
                "invalid_failed_ns": invalid["failed_elapsed_ns"],
                "isolated": matrix["physical"],
                "cold": report["resource"],
            },
            "mutations": rejected,
            "counterfactual_only": ceiling["views"]["all"]["off"],
            "all": stats,
            "passed_cold_criteria": report["passes_four_blocks"],
            "search": {k: x["pooled"] for k, x in decisions["studies"].items()},
            "strategy": decisions["decision"],
        },
        "skip": [
            *parent["skip"],
            "training_from_v350",
            "refit_on_joint_holdout",
            "reuse_preflight_without_cpu_init",
            "reward_unpaid_labels",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "service_level_interaction",
                    "time_to_first_hit_advantage",
                    "novel_hardware",
                ]
            )
        ),
        "forecast_rejected": not report["passes_four_blocks"],
        "training_labels": decisions["trials"],
        "production_training_labels": 0,
        "measurement_qualified": False,
        "device_execution": False,
        "model_answers": None,
        "cause_confirmed": False,
        "isolated_only": True,
        "metric_deltas": PINS[TRIAL],
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "new_hypothesis_separate_engine_and_hardware_qualification",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
