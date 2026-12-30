"""Link row discovery, blind operator learning and whole-engine losses in one advisory lesson."""

import sys

from ironmule._experience_store import encode, sha

from . import dream_equal427_learn as teaching
from . import dream_equal430_bridge as bridge
from . import dream_equal430_faults as sabotage
from . import dream_equal431_inputs as overlap
from . import dream_group_record as paired
from . import dream_matrix423_memory as prior
from . import dream_offline_record as journal
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "f69bc3802ab1e6f774bcad92522855b80a4ceb75cc6c78c2d963392fb4e5c620"
NAME = "equal431"
FROM = "matrix423"
PREDECESSOR = "lesson423.json"
PRIOR_TRIAL = "attest421.json"
TRIAL = "attest429.json"
MODULES = (
    "equal431_memory",
    "equal431_inputs",
    "equal430_bridge",
    "equal430_faults",
    "equal429_score",
    "equal428_study",
    "equal428_verify",
    "equal426_study",
    "equal426_score",
    "equal427_learn",
    "group_record",
    "recall",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account422.json": "4f019df3e6c64aa6c452eaebdf5f247e89bc78bef56cc025de43cc32035a96aa",
    "attest424.json": "b747978965a3605b2e47cedbcc9f9cccf7b742b937ee681c6a65135ad5dca566",
    "attest426.json": "3e64d748fee1a5df23e2859adf6391e1d95ded9e926aafa85a64f6f6fd1b70dd",
    "attest427.json": "4bdc702343e3e4c26ef71436c706b65b4a8e7cd65e324feb7977d9a94d0d280d",
    "attest429.json": "658faee82da3cfbed50def65114705bbe784febf26a03e35ba6c963d9f02c5b8",
    "attest430.json": "d4d341c8d9553840226a8dedc8e4a77e02a12bdda616b993bde6097a6f80dcfa",
    "balance428.json": "e5b7d36421f586d7421b7c0bfe87943008af6eb2c6fabbf3a5434fb2966064ab",
    "before431_deadlines.py": "9cffe03c4baa68e8dbdd0d0599168a0150560c4b0c6a3119834e79656189f80a",
    "boundaries428.md": "38779c97aa33ce7c99e89552bcc6db52eda139fbf86a9ca75fa2e3022bd86666",
    "build354-checked.json": "5ea8e388679b0f1bb0c22282ba2eed139a620ca54c0c66e8b9786e2af68228b5",
    "build354-release.json": "27b11db71f353d3ce59f362df423fc08b455df9fdf7f4e456cacb3436e758bef",
    "build425-checked.json": "bff39aa66524acb8f4a8a22c86aeafa1d80ed07b0e18b8c283a2964328b113f5",
    "build425-checked.monitor": "11cd39c1c4f2cc3a5289af2866e8b6c2225e1938d2a4eec73a6dafff4aa95bed",
    "build425-release.json": "4d8c9c784c23702cb2cb54b54e9374401675a325fc4c7ed4d81f282341f9c28d",
    "build425-release.monitor": "5f7a1fe73c69e8b56a5fbe15337ee61a47dbde308ba6a0eaf47ef8c85fa7f9b4",
    "build425.py": "05621cb5abae3f37050fb61cef01b7f80e581f450acbcf96a469b763d7b3c6b2",
    "cli_eval430.py": "6b194f7b8238243945c253906a6c6f49697f9b340f067c22af8313df96f47d29",
    "collect431.py": "8aa5f76a5116ed0dbaf132b92037de989e57c21f643a2c9a0eb1c3dd50bbe108",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "count429.json": "5f8cf91cd4c65d0f30ee2ce0b10a62cef5182bf21dbba9c88ca3d30bedff07d3",
    "count429.py": "baf9c7e6c1a4e82faf0f0116b1ca111f31ec340badd6b9b46d4e4dc317188a89",
    "engine430.json": "7fdbd8e37753f299c40dccd0256eec3e5e7c3e944df9bc8eee2ff31566f9756c",
    "fault430.json": "06ae3a4226d7e1dd4f17bbfd0f74aff46a0f356458028823aaa26b1764588e2d",
    "fault430.py": "858ca7c19d11f3c4ddf83a4acf7201d0fb0a1e03e6c878127aa30fa063ac40aa",
    "forecast427.json": "acdf4ce8c4a91b4eba87dd5b89f5f8c6359167b4ee840176ccb179c80f4177af",
    "forecast428.json": "d363f1842fb5b8f0ffd9ac7632e7a8ffbfa12876c2b41abee5144c20ad523a2a",
    "freeze430.json": "379c21bd5ee49b245dc11c9061e2fc7ea4d41fe73f77097af2b6932a08ab6baa",
    "gate426.py": "d488354d1cabcf2e1cf0447b9e8450f332ebca080eae04745be87b9d07d38d2e",
    "gate428.py": "75056ce2ee22c557c938a5c48a8f9d37883880987a4ea5f5f85a07f90edc61e0",
    "groups413.json": "12a0c584791d673f3fa5d228a5618c47616da9c0703582f988950f9a35a644b5",
    "header431.json": "2069ec89fd37deeb5fb9aa0bd495e832b0e44291d302697a95d18e5ee94fc9d8",
    "header431.py": "b7c2de86b1401aeae629fb4e0aed2d6cd8d5ffcd7485171df7fa3dcdaa667ae2",
    "history425.py": "b3fbe9a268cd70a22b2cff1f9e19f56c1171e46eb9a6b8e0f38394a23f5b9a10",
    "history431.z": "80f6d71d82ddbe3ebff306a2e86d7112a60f5511058e583cf9c3d0cf4c057991",
    "input431.json": "bac9ff16b817e47dde73c3c8740ac8e607f58c87270a0f767f6c5ad6317db5df",
    "interface430.json": "95f7663cdbcdc1b8a2d251ee78bface7f7db1379317496c0530b2cb002aa924a",
    "json431.py": "5a3f7d1359ac551d974799a09f0b40512bcfef262ffed9dd73e8fb33b9e52705",
    "launch424.py": "61cbeb1e5d012226cfa1fb8cf4ac92a668c70c48a8221a5d86ce8e11d23a7b34",
    "launch426.py": "5cea1e4cd1155b7f2b3e476b2fbeb621b98272f41bbd104f684fcf3a2b7ec741",
    "launch428.py": "e2276475affc551f9cf9accb91d339221f5e2823254225c8f8a0e25859fb8132",
    "learn427.py": "1eef99c7563b7c36d2ca2a38cb565dcdc446a6c31323f7d7a7158cddbbfdb7e9",
    "learning427.json": "953927d522f8dba98fe703d20e3f6fd677dac4a646188933c27215ef49b43b69",
    "lesson423.json": "4f728e51794eedb37de16a118523e3ead7af39e1c1cebc67d0fc8f3fd5ef33b2",
    "lint430.json": "87bac06b48212a548140add086e9416c0297adb53cd13050d56e3c640b5ed461",
    "monitor424.z": "8801dd0d9d65d8bfc7e8c1fda4de463dc3ba6c0ef788a678452a7db2296c11f4",
    "monitor426-pre.z": "bb2d0a6753d98b7126fcbd9a3816b6986299acdf5f9cf615e74b64b3974f941a",
    "monitor426-timed.z": "fc32e1a673784aeaed93d07a416b7dc0633febfd159165660fa392fac324c64f",
    "monitor427-pre.z": "0ad4f3b688ca4eebe0502d654945eb87abf0e174c26be0260acbef5549ce5f14",
    "monitor427-timed.z": "b2f223666224274bbb933d107b08f9c8bc783677936798f9c0d2a587467db4c1",
    "monitor428-pre.z": "a44fa8f0f17b573ffa42bf8d0af51c045bce247972809e9f65787b1d6f1b0843",
    "monitor428-timed.z": "de8234398e33dec49c6387e7d1aecab4ae6409cde0ead352d1e0aad1136c5b0c",
    "native431.json": "77315e5f7c8d1ec68dd483bc2e72e578a4d92492b093272391a73983ae89e029",
    "parse431.py": "96d39eb521ff618a81e344e9e8ca9b75f585bdabde886ba370c34c525ce9304b",
    "paths427.z": "5de6a0f7027d4d7e55d10864c5665ec44fb9ab9371ecdd2805983f23a5673ae3",
    "plan424.json": "3e33b83b13ec25f4b7440c35343726e5d1ca5d44f4cf2b91debb10b7078279d6",
    "plan426.json": "1a0596340212cdaae8b817a8cdb03f1b31422348b0f0d73919745b77d878ae46",
    "plan427.json": "9e5ccdb5434c56713d628b29f3cc46a09b8eab7c790ad73d366aec45a857230c",
    "plan428.json": "9ba90a5b14f3a63044a3cfd2166d1c4a330c49c6fd677a0295851a96f4a86c55",
    "policy426.bin": "e716dfcedf7aaf37ea8c312b4e43974e39d9092720a26a17d108dd30717084e6",
    "pre428.md": "d2ebf86a47948413a3af58b44793f56ec95ca3d79aa264d09d6c42a199d23a13",
    "preflight428.log": "ef9250825112ade2bb600ac7813b8942224674fcd5b68aedeef5b57bb0589c9b",
    "prior425.json": "58bc7f38e1f40bd00ba7935e07e9af70fdbc9ca177a22f55c91ef0575aa43d00",
    "prior431-dream_equal430_bridge.py": "eee5eca14eebe70e72cab47f3ec921413e3f198acf038667c2946375f460fa7f",
    "prior431-engine_evidence.py": "f5f2007891e495a6a07a4e698f33dcb615d8e1a505c7fee0304ebe6d89f4c820",
    "prior431-test_engine_deadlines.py": "72b77096611ea65d5adc2e22c2fb3deb0e772723fc93c77554d5a0d1acf0df3b",
    "protocol424.md": "e2ad58a83fe322d8ccba32db55b0e2e5cf57cbca63d7f1771d858850202dbd3f",
    "protocol427.md": "5c7cbc89912d2daf9b44718cc0f9986eb9037cd72933abfc7f8fd86e23494b74",
    "protocol426.md": "06774aa4830f48e3816b0d514432998d536ebd38dbbd30aaa55caf97c8a29751",
    "protocol430.md": "3643a3525cc32d732dc6e73bbe0b24b2f481e842041db1cb411e62f9a647d31d",
    "qualified426.json": "ef5b7485dd87eda9b7144f1397e7d8ddc9254aed52bccab12f75e2e7f3239169",
    "qualified427.json": "45ae13a6de4f7d48f100ccb2138dc2de4d1a77a12c64f013bc20bea19885db9b",
    "qualified428.json": "ad2e462424744eaebab1ebe960fbaaddaafa45e526160a3c1bf1f25c69b8781e",
    "record424.py": "555817ec6026b243dfbcb4790aa913501fc6d098d1026e3d7c6d08286bdf5d6c",
    "record425.py": "920a3d5ca014559ef2f10eeefabb5013943cf1ee3d3151ff06789dd4c77d5f7d",
    "record428.py": "80235723d084adc830338cdd1c550f3ac51c0d87931b233b6b7270bc3f9d3818",
    "replay424.py": "10b718ee3fbe2831f264239ef0f1f9a18209fb01fc2a4d0ec04af6e67144e40f",
    "route425.json": "30b594a989d02f0a967cb242c8775dd61bfcbb88ae7586fd8da34a06857b9d36",
    "run429.py": "1989bbe9af7cd083baf8661a8e60e73b8798bb63ca6fb5338579449c3f80dcfe",
    "schedule428.py": "74fac8cde33760ed95251c151e96f58b048b21f542cd1e1c70bbd1b1c94552be",
    "score426.py": "bf6a095bbab7a52c50b5abda30d0e3fbd7dd2bf9f6eaaa2106bb63b5292df5fa",
    "score429.py": "7974a1e283d1ad96309ba9a887f82d2a1dff4c6b6e44230b71793d852b6f74bf",
    "score430.py": "6a62b7df09631d2a54dafe4ac6bf390a8a37e30bc0fcaec2fb94c26deb1f5e09",
    "series426.z": "46159a30598b394d43d7dcb3c98253985a4bdfd024d3e26410adf177444a27d3",
    "series427.z": "6ed3e42bc00e5f95580511ab5b423a51b9ebeac376036cd21db4584a9883c7eb",
    "series429.z": "a49026ff79fcac5773292164d29113c50cdcd4eafc4205398d71fa489b724b60",
    "series430.z": "51f4eb7ae5b0c81c9317e33e63d10e09b030fbd17c392b9d4cfc7b814da04ea9",
    "source425.json": "2349d49be6e309591a09385598e84d105d5e7e3238e81803961706559f6c0cc8",
    "staged424.json": "091457785fdbbf36d52a4efcfac52a67715539eb263c1c51fca819a17051b8a4",
    "staged426.json": "52d07e9f0dbd28c94cc49c7947db1c258e6f7daa4308fda696f81131a5d0841a",
    "staged428.json": "825da42e4da93132692c71f8550bfab3725607160c77d49119c727babc95f28b",
    "timed428.log": "0d5b04248369bb1bc7c4264744447fe524d43aca6ba346b94617e14dffe6c69b",
    "wave424-stock-0.z": "deb2987f3a62724fdd44f47064b205e0910e44a2a06bf7f0fa29818ba413621b",
    "wave424-stock-1.z": "45171e5f9f685dd1e1a689bddff6f2d333c4aeb1275ad16ce5b21266a62efc79",
    "wave424-stock-2.z": "ce9a23fbecc883821d3989bcd962f32d2684a84122db48ae940559ca5f31c077",
    "wave424-stock-3.z": "05d3e06b21f2e583bf6422bd950870d772ed1e250303a1b1a5c1a87833d11b2f",
    "wave424-stock-4.z": "dcd8d9f271194666531f8d849b1399fecc96227d7eee21583d75512b4c545d41",
    "wave424-trace-0.z": "e2201b504a669905215d96cb7377213b21b3e668c1da1a18380b12321f86a525",
    "wave424-trace-1.z": "ea9fefac0b074d275413a4264d5e7459006d054db875925f89d904e0ad35072d",
    "wave424-trace-2.z": "7eb5ee82e098f5d0ca82f77ecc1866eeabc9f380351ced26dcd36ebe9c22dd6c",
    "wave424-trace-3.z": "bf4ac7763491dbd02261740b7ccb6b6f5574a4a1e56a66735751a9991c2fd8c5",
    "wave424-trace-4.z": "fa98c390db6c5d29be2503101848d3ca5e77582e459d5acd19ddd8624106264a",
    "wave426-0_checked-0.z": "0122a3c3825ef47318e3d48fc8097130ec11615cb4951cf222b4f807e35b16d2",
    "wave426-0_checked-1.z": "e66d9767b891855193bb8858eb1decc5fed369253331c175f6ba5a743e7a9c49",
    "wave426-0_exact-0.z": "08c195ff6c3d811a52ab66ca42a40b401585253250559043b2abf1654d6f338f",
    "wave426-0_exact-1.z": "827a31f2cc635a7dad80d73c9e9c0902041c012c522b66e6170ddda86f7dec6e",
    "wave426-0_stock-0.z": "0ffee4fa6bbcf08dff33888b46863dfcd4bbd34893060479df3aa3ef2dadc3bf",
    "wave426-0_stock-1.z": "49ffc6c1e8a15d48884ce84c28bba66a028357cc40c1fcfb5a5ce5c973be0721",
    "wave426-0_timed-0.z": "e5dbdbfeb1e4c1988238c544bc0b2a21f18ca62df1399adf78e2b19f7b287329",
    "wave426-0_timed-1.z": "e94c2649a1869bcd2d1919c70edd44d3c940f4153074678555e38d9e8455a48e",
    "wave426-0_timed-2.z": "8793355d2dab6bb59a2b78b49a4c6d42f3bc80218afed883fdee0f4dce9c2643",
    "wave426-0_timed-3.z": "7816acf5ac9c83f889aa5a67ac1d91e811d358f8cfc2a0b40ddffceabb38993f",
    "wave426-0_timed-4.z": "cce1fcedd4e4ff15b230695a134762c9d4db1ac819fbae8d5994c61417834491",
    "wave426-0_timed-5.z": "08b1843ea1fddd6422546cb9de4f518cd6adff593e490cd29441e3ba43497218",
    "wave427-1_checked-0.z": "f35646f84c948143474a09844ef53495fa5fcdb1b001791f69b56c1c5466a84b",
    "wave427-1_checked-1.z": "777a5fd18c6f0297e05149edcd44922db673573e4f6d80ef43498bef03f5d665",
    "wave427-1_exact-0.z": "7f7fc85116a02265711bb4283451c073edda6132df54245a28420a6dc5984183",
    "wave427-1_exact-1.z": "a50c2736507a44248055532deba2c5544d9043042ea5c1189aa2cdd7ec85d5df",
    "wave427-1_stock-0.z": "ab7373ffaf141524a26d86744532af2287aebb253424c41eaca6d9e0aa672d1d",
    "wave427-1_stock-1.z": "7155e993afde0c0ef9c948a778f670ab3fffb9c832865d092401982acd32eeeb",
    "wave427-1_timed-0.z": "87b38e1ff9a70d5fd1f05dc38d8cd3b18617bb971d75d219396c2bbc7256dae0",
    "wave427-1_timed-1.z": "5f19a70c37386bec1134f70b2616fe37dba42ada8c77e453af19e58522397ff3",
    "wave427-1_timed-2.z": "780e9767e5be497baa17e1bb18cec8eba7f84af12c99faed0de6fac394de654a",
    "wave427-1_timed-3.z": "c529d752414d50b9f8aded6a4bcfb5f5c19d4e85e4b304fc6d8011d44fc19db0",
    "wave427-1_timed-4.z": "0c4cd545e1ed481e8bfd1b4b8fc13434aa733c4a51a6c407f0aafddcf4334f82",
    "wave427-1_timed-5.z": "d36f28d3aa50e2f1135820023693218fe04df7233a194daae1214410ee08a53d",
    "wave428-checked-0.z": "6d4123b0710bad4e1ad243252b44308c04ea985b6eaa39cb8986bdd514b0b707",
    "wave428-checked-1.z": "8c8ace0373cba4c6016f9ea1dfdc177f4c5bedff7fe17abae01c85d9f80878ba",
    "wave428-checked-2.z": "6a248990a954db2e0879cf3c2ffb47e935c73d2cb11c0be014a0898fed56c37f",
    "wave428-checked-3.z": "6d3773f5757f2bef8933b2fdedfaed6b2b90d8fb98856b0b68c5ebd88c02959c",
    "wave428-checked-4.z": "5981472f04ab809689fdb909efabf20f307273e149a9759e59e0410fcc078de8",
    "wave428-checked-5.z": "b8f97ec657c970896bb41564700bb8792e1a7bc6a6f9e2fc9bf3bc5645402a62",
    "wave428-exact-0.z": "11cb9afc2e3f4ef77f96125f500c58c695b92855ed2867d56289987d93847fa3",
    "wave428-exact-1.z": "0ba96e1e8d60b04aed0b6ff60a9d21bacaf67beddd37fdaefc1a0151607ea7ab",
    "wave428-exact-2.z": "24742a828b1f680a55057c2f8ef121f77130f3a93703a42e9aa6093541e1f70d",
    "wave428-exact-3.z": "daa5367bf3c44b67828b4e2e56338d95090c9251d12d87de952e39515bce566f",
    "wave428-exact-4.z": "39438a5aeec25aec3d0d1d2dc58900c2d341967c74caa2f5d934d12ff4488b06",
    "wave428-exact-5.z": "e249b221ef5b0ffc0e7d80ea337e91baa3fccd30ec4670908378ee7ae31f0a3e",
    "wave428-parent-0.z": "34fcbc35e919dd4aa54f2974c54f7eb432e86e6e7cf8ae05e787eb9fde2d3821",
    "wave428-parent-1.z": "50d22747a9f1d38256856bda31a49aba8d12aa7e695e8c499e1ff68bdc55c5fc",
    "wave428-parent-2.z": "def12ab0b23ad5e0ddbca3c954213c96d8981ebff1337c78637d71f12e4f73bf",
    "wave428-parent-3.z": "43e6be0375a2451955cb66c21d3fd3161d5f46faee9bbd4d012d1e82c32b1dad",
    "wave428-parent-4.z": "0638a99efdae0e37c8a1821b81adce076105d3e4da9f148576140d2984ca0d77",
    "wave428-parent-5.z": "25c0b19719c5792de9811fd2a40920a73e4bb1917f405db50b08c93bd7efdd2c",
    "wave428-prior-0.z": "8d5e8aab5089b4ad44e6d786e20263e7147b06b35b76bfb6db6587334fbad48a",
    "wave428-prior-1.z": "b9ce246749b2d7171ad81e468bcee63cd4015f41e2932b03a6dbea49e38d69e7",
    "wave428-prior-2.z": "6c8b409986ecec47a31914a5cd9c35ee4dc78cabe24dd3d107528698b8368212",
    "wave428-prior-3.z": "819ea8b61f1b1ffcf902d93abcdd9af4633ca505015a7595bbf6b1a0a54692f0",
    "wave428-prior-4.z": "3903ac0eef6970e276655dd72e277c262aef377ea51c9bbfbbba3a4e2697e565",
    "wave428-prior-5.z": "97bcb257f8a31860bd76cf958c2f384bac0ecf4875fd9c673d8e643148ae7233",
    "wave428-stock-0.z": "552797a40b122ad4854e794e33e98a9cc8d261c47460a4a38762090dd1476270",
    "wave428-stock-1.z": "4e2924b944cda3cb6d59ccea3d8913b65583dab1febdbb780f33eb9ba758c46e",
    "wave428-stock-2.z": "d88cba224aa0a74f0abb34880cbd1591b899f6db25863d62e11034bb8a015c62",
    "wave428-stock-3.z": "e3235549be15ff3c6836646bef583dd15733743e8e74a90d0cc0fc2294b88f33",
    "wave428-stock-4.z": "0e5f1bda6353d8fcd4cb11e0598451eba17a78ce1916d8965c11cede335aa84b",
    "wave428-stock-5.z": "4e3cc4ea732634cd08e1ee81c579e34fea64a5183895e96ac75206ecb30844f3",
    "wave428-timed-0.z": "fbb82822ab1815d4f80837d7cd152307ae8a88e96634503ec1757ad380bcfde8",
    "wave428-timed-1.z": "052a1095fb0e1df89e92365aaa2dbd850c5818c6e3cf8f33a1cae2d207eca312",
    "wave428-timed-10.z": "7718da696aab225f1c4959219cf43deb091a78f1ceaa2768b44afc08dc07f3a0",
    "wave428-timed-11.z": "362efed2e1223dd04470d400694233b71e0bda72dc593c82f7c05b783414966d",
    "wave428-timed-12.z": "859869709e25acd931c41c3e1ee5e892c5a8a48815532c31559929019a728e2a",
    "wave428-timed-13.z": "0be0e4601a11a94869e03b26c7365f7896df51870433b9fecd34ba68ff0dd744",
    "wave428-timed-14.z": "f6d4e4c61a9936dfb5912834897555b5ec3b212fe2b64dc9b44a8e2305ed6e38",
    "wave428-timed-15.z": "2fdd7fee44cc93ce2098e988cb9b25e5e85e1d3cc8c5584937b2f214cbf15adf",
    "wave428-timed-16.z": "01818dc30366d589026278a3e0e70f84a218bf1b1921bf6cbe3203426ec61ac7",
    "wave428-timed-17.z": "607e39410af45f34513303f5b4d9e93a63fedd19bf8f8dcb550a54d345efb057",
    "wave428-timed-18.z": "3178e2ba3d2521fbb4dd6aba6efd1b7bc1c8195275b2a1c83276f75284c09bfb",
    "wave428-timed-19.z": "9006e17135bd2c28f4b9142d829a72c756dd8aacbf8dd91bbc1c8e7ed42d3e4d",
    "wave428-timed-2.z": "8892fb06360e785debd647bc8187b40c42c6363d87614884f754211cb5c9b621",
    "wave428-timed-20.z": "6e82e33ca4b05299ac25aa2aecdee8581a36cd5a47643af69086c64e743b157a",
    "wave428-timed-21.z": "0b18ece7a82ab98d514e573fcc5657d2ddf883b5a2b8c98c4569baea8c962505",
    "wave428-timed-22.z": "73a51ebb2fdfdce3b171285cbc989c3d140fda95ec40da0239146843221ee19b",
    "wave428-timed-23.z": "049b4caa82bf41a2a2b954404d95ac235aa6a53833ba6382dbecdaa9271584da",
    "wave428-timed-24.z": "b653d5f2c2f0f6af9f083a635b3b6f5d80c6d43e81bb7eccfd93c57a738dd695",
    "wave428-timed-25.z": "121091240c38fe522e0f04b9966213323ea6df899a6544b9d5243653e6395fe7",
    "wave428-timed-26.z": "c4dec17a7e69cea8394e7c4522973f9f86f9c4658aaa40c224e3e82be00072c5",
    "wave428-timed-27.z": "9e0dadf338bfa24cc93d9f56ad562509d8cd2f7b5b90ea99eb62e9e085077d0c",
    "wave428-timed-28.z": "7abc4085b20114ff52b7e6bd8a39d086a1f738798d0222f2d1d8a050469fa56c",
    "wave428-timed-29.z": "f1ebde9a093c26a61b0fa10032e9454d739b02d80f7f1f76926924b0656edb70",
    "wave428-timed-3.z": "2534019a2b656f167589894fa4e273541daa5dfd4ece6df95c2f43347c2894fe",
    "wave428-timed-30.z": "6346bf5667be4fda2161f5270fdd8a184c98823393a119e6bb3f2fd82ced5696",
    "wave428-timed-31.z": "66d87ce91f2f3b47cc437fb3802c42bbebf5b0ccb40b75db670e70a92770dcc6",
    "wave428-timed-32.z": "9e83261aae25fe4639f86564389bbc2f2f3d2e5d6c54cf1782efba39e71c75d4",
    "wave428-timed-33.z": "725db0c5a7de7ac004f212ff05f82c61a459dc6c203fec87faf0c64c2048e410",
    "wave428-timed-34.z": "a701e691f14154d26593cdc6ac2450a6ccdc9c3519b2097f7e7c7899f9f98e4b",
    "wave428-timed-35.z": "95367a02e50e31fe1b7607ec5d6638f32c29e20ad09f98630085f024faa4a437",
    "wave428-timed-4.z": "66f2ac5c2253b220cdde2346857b22cc224048c8f731d307c0f27c7f04f43ce0",
    "wave428-timed-5.z": "76f13dbee3bf8b978ac255c852f2048debdf7b2fea7b925ef7066972c2aff403",
    "wave428-timed-6.z": "bab02caa70a6b7c594a378d8931a37e209384300b7b4b37f5df845be8df28f17",
    "wave428-timed-7.z": "7fc77d9e1b74f2fd0715902aaf9b8b899c68db2d7cc5b25e824056c63adcc9b3",
    "wave428-timed-8.z": "bd8aeb7f964f2b633c72ebf5f857020792679bb8b46f50b818c7165c3bd5f680",
    "wave428-timed-9.z": "4c9c0ec019819bccf9da0d76c2c9d0c8e4deea77958922933f46b1ca4256592d",
    "width431.json": "d32be2e0be8f8eaaa0ee9889b067e278b25974543aea91373aaac277b2d950b6",
    "width431.py": "88634a0753bda593019effc06e8199f1d5d053afa7523eb793bfe57a63ae3f86",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/arrival_forecast.py": "cc92b38f93ca9ee741bbab9fdeda2f2a30ac629f1213c37d3e713ba534fa642a",
    "ironmule/arrival_plan.py": "60558ed010ac03ed7b21ef3f7663c2892e6f14e30ab985606f9c140c08845bb0",
    "ironmule/engine_deadlines.py": "0ceb4f38b19deff7b351c77d5f775641808342aab128772205126a594f62845b",
    "ironmule/engine_evidence.py": "0568c5392a64c86cd78e1be745338da46cdd29266ffff8efcef2e72c48caba65",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/matrix_experiment.py": "c9d72173d29aeeba1ec0629f45423a3fd8f01b894420c852aa3a3b649ce4655b",
    "ironmule/matrix_layout.py": "2f362f45f39a07a22a80249874bb380011b4486d5547577a521b300f8a066e78",
    "ironmule/partition_probe.py": "c93bd275d5d59973beca883b583e6a8ac37c174f2b9c7e8ad5333927f57bef05",
    "ironmule/partition_reduction.py": "ab972effa3b394f4f92abe21d4bb9403195598c97bdbf9c0a28a5be9e8e9ce75",
    "ironmule/row_reuse.py": "590e620c12aff47dd38994958d619dc2969af44b2e1a64ddf2b24313992eddcf",
    "ironmule/row_rewrite.py": "5ce57371a8470cb3e9dfd340e31807bce203cfb6012cd7dca1d378b2d28e41c3",
    "ironmule/trial_ablation.py": "7aaf349d4776b89d6830dd11b1446e74f29de9d84d2fd33fb1e82c24806bacf6",
    "ironmule/trial_book.py": "de61a3a078f5478f42fb3e7670a0be5e44d44455a40392b62f4f822b7aa0fecb",
    "ironmule/trial_coverage.py": "224fe900a44153fb98bd9570ea2af1198ede0ac85846366b6a8f806670a3bb0c",
    "ironmule/trial_curve.py": "340fdb7b701a37924aee1ad78a5b2c1ca8177f6262875869b3f0f6cf5c5d2a3f",
    "ironmule/trial_evidence.py": "03c2f2a108b98130b95d8715edfba6aa5297d89d84403f74163bf27c7f2990e5",
    "ironmule/trial_history.py": "245dc35fccd4dffc50af57b91b410c7ff5fcd8f52cc927c9a4cc6efadcca136b",
    "ironmule/trial_policy.py": "d48eb4e43f6ad5bff9f131026eb703b2168f997a8307c3ed5626821398f63b83",
    "ironmule/trial_repeats.py": "31d59c6b97f24e46369540c78fcddff189e596e6ed2d344672440c17efe6548a",
    "ironmule/trial_replay.py": "f186ca6faa174adfb25b6fb6ebc79ee456995bdb04ef3b57ad05c0a1aefc1681",
    "ironmule/trial_risk.py": "2a73266d5edf71a832a3a75d7bac4b2e8f16da0387eacd17d126cc8521f7d375",
    "ironmule/trial_tree.py": "69f50c304e8c04f25b936d717fd8c6e2a7c1151f8e2dac8e7726f7140f5c71b9",
    "lab/portable_gpu/dream_address329_memory.py": "b1fe11b01f2a254bb1776e4520eb38a27931adae47af3b294af848c1c4617c5d",
    "lab/portable_gpu/dream_ancestors333.py": "5d7393b17a0b9aade5bc27fe133b17deb7a98fa356df68a32512a9b75d54407f",
    "lab/portable_gpu/dream_bank276_verify.py": "2f3e7934299c730a6d48beadebb2c94d6577b87c45189dead6711efa6d769363",
    "lab/portable_gpu/dream_bank278.py": "c2d8db3ac7027953638cd6372b6df327994e156f41b9cdcf83106503df565d9b",
    "lab/portable_gpu/dream_bank280.py": "656daab09bf8dd4f4b39836efba3332c4305826c09b74965f34e3afb071e64b0",
    "lab/portable_gpu/dream_bank281.py": "91e1c0bdaf0dbc265f52ec72e7cc33bca56878fae6cf4f52d0273a38ad5ed004",
    "lab/portable_gpu/dream_census336.py": "1d665967cfc755442a4591ae15325b83795710f2d2535540c52f247008c43d43",
    "lab/portable_gpu/dream_census336_worker.py": "c8745c4006b1b4189f48108ee991c95dd9e75d93eff6011186e46d7e4e0613da",
    "lab/portable_gpu/dream_census337.py": "ca09e101fae3270aee6b42a0d31a0777243fe95ca54d73d3da40ab3d1b6d10bf",
    "lab/portable_gpu/dream_census337_archive.py": "06993b040cec5f92da4daa3d5c84581da66abcc8f742b54ed0132d73a92413ff",
    "lab/portable_gpu/dream_census337_check.py": "03401b5e99a4028415b58c6cc8d6d94bc13d547250d0d68b7ef7ecf048816047",
    "lab/portable_gpu/dream_census338.py": "a78cc5a28b389e24fa3809d9bf649e791f08bb527c1515bb2b89233a55f9a980",
    "lab/portable_gpu/dream_census339_memory.py": "125f87f591e5c98cd8003377242d77f17321756162db029b05a1e15f53346c7a",
    "lab/portable_gpu/dream_cold_archive.py": "2884e0a901722edb08f482eb594942edda33247133cde519d8d28884accc2496",
    "lab/portable_gpu/dream_colpair386_memory.py": "fe8682c5330b47a112bf67f62fc226e1daff0c3ca1c19ece10f34c37523876d9",
    "lab/portable_gpu/dream_colpair_archive.py": "6471a726462446513ebb586f8de01c17c806305cc17fd58a215c790436a1f4dc",
    "lab/portable_gpu/dream_colpair_book.py": "4b8205ed7c8e0daa269b28f8fc2034c0bb27c87d9427639edefa569bb816ae5a",
    "lab/portable_gpu/dream_colpair_cpu.py": "f054446accddca7fe80f55ebc6f5bc3cdffe953c3d9be337bc96c7f771e1f92b",
    "lab/portable_gpu/dream_colpair_ir.py": "5aa47111b5eb0ad820aee52f6c163e8aecda1f9f6446fa1e4a4bdfadba66a024",
    "lab/portable_gpu/dream_colpair_learn.py": "a1058eba81566e936d64a6b7973e36d2df2d54ff87513e159141353e9b9cb80d",
    "lab/portable_gpu/dream_colpair_study.py": "7ba4876002fdba5978f1efade03414ab6272b7fcc190ee2c7a22d220193fa139",
    "lab/portable_gpu/dream_colpair_verify.py": "c88332ea88bb2e9732cd7656c374bd288537dbb008f62fe93b0f6be6b2899ff8",
    "lab/portable_gpu/dream_colpair_work.py": "a6e2fd66ac9456e33f28dff136091efde6a81ab0ba34cff59e8ce1fa23b92c1f",
    "lab/portable_gpu/dream_colpair_worker.py": "c28195a18ede5deb531d6b7361cac4a22649f2290fc144d54a4f2bb09826009a",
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
    "lab/portable_gpu/dream_device284.py": "84e51e6b0a12a7f4a05d7ea54a11fbff2cb8442e8d640716179a13910df95faf",
    "lab/portable_gpu/dream_envelope334.py": "9a0b12935ef0fcb1de0e7bd9e29510682e91d9f9aa520385d92fb6b9c65b6262",
    "lab/portable_gpu/dream_equal424_study.py": "0676b640431d9524ed9cdb42f48d494e0e0c4cb8fb5b3ca8550839f41872d336",
    "lab/portable_gpu/dream_equal424_worker.py": "9cf61d63eb7cca09dc3fa09eaebe7b90b2167605d56997b31f15990f2695c0f6",
    "lab/portable_gpu/dream_equal425_cpu.py": "2eae8f0e3f18e66062cdf7f1bf6865643812e89b1aeaa1e1a5e78685b03c0a44",
    "lab/portable_gpu/dream_equal425_ir.py": "47305ca3c6fd041f2a3340eb6ee8077039d4b2a11fb2961a6d1bf6fddf2b1ccd",
    "lab/portable_gpu/dream_equal426_score.py": "763920b8460a588cddd6f409af01fe09ea452fbb0452e9a8d93e3115e77e0527",
    "lab/portable_gpu/dream_equal426_study.py": "49ee6b0610879247f5a2f345c7bab98e04ec84b2a9bacbd37dc6cf5e633f5148",
    "lab/portable_gpu/dream_equal426_verify.py": "6eaf2df74e79e9dc69247f65617b069f83fb953f2380a224072ee08fd19a9d41",
    "lab/portable_gpu/dream_equal426_worker.py": "99798e82110de3d14e869c01701ffba18e4dc6ea1ad5ec79df2343c5fa5a4c9e",
    "lab/portable_gpu/dream_equal427_learn.py": "07f7ba933f0ef6dcde7834d3e6c0b0e6888ce45b69e3d8a80350a5687d6bd5ab",
    "lab/portable_gpu/dream_equal428_study.py": "44ba3b479950fc76777e94c44de6a030e9b2e6f9f0ce8f57ecc62a083b4753e5",
    "lab/portable_gpu/dream_equal428_verify.py": "bd091bd349784a548673cd8158bc615f6189f3d0e764f007af7dda7da6482b6a",
    "lab/portable_gpu/dream_equal428_worker.py": "5723364f9013972891caf16bf217711e0625584f2fedcf55280c402009b63762",
    "lab/portable_gpu/dream_equal429_score.py": "fb07026e1ec4d59e849269c4ac214d521bbd8dd5027d40d33231e44093c5ad74",
    "lab/portable_gpu/dream_equal430_bridge.py": "1de9f48de9cc32db610480fea2990effbd4f7b090fd181932c549e4fe639d104",
    "lab/portable_gpu/dream_equal430_faults.py": "a4f2716f877f1bfc8e26d9864bc9851475059c0cadd2b6b6c21874186bfdccae",
    "lab/portable_gpu/dream_equal431_inputs.py": "5be4fc6d2b793ec4b27445134599d0c5a4e5b42709f430635aaba56c12aee15f",
    "lab/portable_gpu/dream_expert110_profile.py": "4830bad0292b8e0abfdd3cec161aea7dcb51a3e7d480a3facc3c7ac8c45d365d",
    "lab/portable_gpu/dream_expert110_split.py": "099e0b53807e0788e08f89476498dd0ee92d084b5cfe699d8de82e950eba726c",
    "lab/portable_gpu/dream_expert110_worker.py": "cc44d4c55f9dbf8fcbc3d44c66f234368020e4f070dc16565a40f32b9944982a",
    "lab/portable_gpu/dream_expert111_build.py": "a42a739a56fc6b9bba071651526680e2ea5747ce2e9d5503b53b8b6908f0d6c1",
    "lab/portable_gpu/dream_expert111_codegen.py": "23886a935671faa56eb77e402288c6b85e1292e7ad1fffbc8319c8b1b9e78fdc",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
    "lab/portable_gpu/dream_header293.py": "216180e3a54cd1315b17323dcae9e480491dfa41617ff6ed211b33a588f4531e",
    "lab/portable_gpu/dream_header294.py": "3de47f7d35382a98fb09365bfb17d45795a56851be9bfa1b2f6bca7808df14be",
    "lab/portable_gpu/dream_header295.py": "137dfbce3174f8ae10fb4696e7cba41570ffb94dfe811d0e734c7550c59a5fed",
    "lab/portable_gpu/dream_header296.py": "6986e1df9fb3c160fd0aefbcf0482781558fa81f7b47ff718ab5230f5fba2795",
    "lab/portable_gpu/dream_header297_memory.py": "4956176217ad6f202150f0c6ff3bedfc65eb2ca82be8c864cd8540f6b699821d",
    "lab/portable_gpu/dream_historical.py": "910434a6cd5982d86e0ca231ddcefe5cb537ca1e11eb99c688d73f555ff37357",
    "lab/portable_gpu/dream_inner105_profile.py": "d3c1d02eaecef13ee6348093406212e1dcc2c7107dd6b8d00d9ec5c45feeedc4",
    "lab/portable_gpu/dream_inner105_sandbox.py": "f57fc6b9664c29e6d40ce1989f4cf1fbac41251ad6bd910184b59b1bb42fe946",
    "lab/portable_gpu/dream_inner105_trial.py": "6a7ab91ad98921067c5c61e0e687ba771ddf33b26af7211b613debfc0a0a4f00",
    "lab/portable_gpu/dream_joint359_memory.py": "6ddc7b53b523f6ed33520e6d9c8d7d60f8c49db60008e4239b21af4285cda9ea",
    "lab/portable_gpu/dream_joint_archive.py": "571034d90ca44170768ae7f5c8ce665fd6f8cad32f3f5756e3ee51ae6e303dbe",
    "lab/portable_gpu/dream_joint_cpu.py": "afda99b45fd4766348c1ba6dce9ecf1670516f83196d8a9a6d7562e5d42d50f8",
    "lab/portable_gpu/dream_joint_forecast.py": "977384d2c5ed9017eb062fec51f94d1c10879d162877501e18574d8d9f9107c3",
    "lab/portable_gpu/dream_joint_pressure.py": "384c028ea0a9216021f6b2f0cd186c2de49a5ec74ce0094daefd3b7c7d7fbd8e",
    "lab/portable_gpu/dream_joint_study.py": "20518e25a65df68efe509e560c951d185219a9aa36bf187a2241885b72faf264",
    "lab/portable_gpu/dream_joint_tail_risk.py": "4a6453a994a5e50c1c74262a6bbb7f022ce7579fee93f51a1443d08a18a17d04",
    "lab/portable_gpu/dream_joint_verify.py": "97ccc0b78c71ef52a1c6add6d54e1a6b17e28f4cc6071e6cf15df0b928d23ff0",
    "lab/portable_gpu/dream_joint_worker.py": "e2c025298e2837065a3001563f0b3517382db343debeeb10e990ec218b9ec6be",
    "lab/portable_gpu/dream_matrix410.py": "936a542f8794590a73758f22d37d973016f1fb00b95266e57fb37e4383b51983",
    "lab/portable_gpu/dream_matrix411.py": "ee7b8e1795d5959ae3485d39c310fe83f1cafb58e2c9a4a2be14f1b913915d45",
    "lab/portable_gpu/dream_matrix413_capture.py": "3fad8e8bd7bd10340424748eab67733f2f31206943ff503d6a462c9d438afeae",
    "lab/portable_gpu/dream_matrix413_verify.py": "cf3bb259c43725d7b0d7ac9ce57f01a66817d66d8fead6de904e33edea3766c5",
    "lab/portable_gpu/dream_matrix414_oracle.py": "5b05a02ba3a5291361bc637aa3c98047ba78b5ed788824e0596c0984f9dfc447",
    "lab/portable_gpu/dream_matrix415.cpp": "ecfa1500829b063aa63f06d17643b17d85b73f5e4d094d1c8272a3547ee01afa",
    "lab/portable_gpu/dream_matrix415.py": "21754071da6c266602ae71e962254e0467a137ba418a3f5da4a2b79129ee4a13",
    "lab/portable_gpu/dream_matrix416_addresses.py": "32b5aa1002982ac37f0fdfeec9e70f1f07df140f483f9c500737ffa7f25eee58",
    "lab/portable_gpu/dream_matrix416_profile.py": "e4708053f3c55c25690621fbce5d74af70c70f5c3dafe670d8c9cf8bbf310ddf",
    "lab/portable_gpu/dream_matrix416_reduce.py": "b5eb8e256480c378bb892682f861e9fe27c105a1d90a3706cacf5636d32f39d8",
    "lab/portable_gpu/dream_matrix417.py": "811ba3438ed6ce33c46da41817ec0fb892de65b08a4925a3dcb277505035e85b",
    "lab/portable_gpu/dream_matrix418.py": "e741888b4ea22ff3c44855781582d740973ce28ddd3cdd21cd72eaa3aa13d5ed",
    "lab/portable_gpu/dream_matrix419.py": "fd9a2177b276674917cd8caf2f46e939bc11667edc6fa52b518d11a8104dede0",
    "lab/portable_gpu/dream_matrix420.py": "ee1f1e244041f246398347cd54c527d7439d1c63d47fe054ed631e07801216e6",
    "lab/portable_gpu/dream_matrix420_receipts.py": "6839236dd2857a080ccb99f8749107668d33f46e0b28292b4b813b1275505bf3",
    "lab/portable_gpu/dream_matrix421_addresses.py": "202333427d2292a7720c1b4cacca48dac088380574703fe486a20af706c76f5f",
    "lab/portable_gpu/dream_matrix421_study.py": "ca1c568ac5480de7c7b03703e36b5e592c2b168248799d40485f88756316d26d",
    "lab/portable_gpu/dream_matrix423_memory.py": "eb3933f6ecc93d8887a92ebb0d40ed2f42e66480289f77449d60f30c0e5c7fa1",
    "lab/portable_gpu/dream_native_cpu.py": "009ef0e9e48626208aafc93d53ca5a24cf526268f8f9898301a2c1915e75a3de",
    "lab/portable_gpu/dream_offset402_memory.py": "e361bccb9849635c5919901afc8531fe60241557a509b55786d4c4d8db60c40d",
    "lab/portable_gpu/dream_offset_archive.py": "e85c9d5e33ed95ebba0f342f7e7db870fb2ab21dad1550854f75dd9f3013094d",
    "lab/portable_gpu/dream_offset_check.py": "7c2a3cf5b435436013ac6790351c4845fb94e9ff39a3024d701b146ad8be5b1a",
    "lab/portable_gpu/dream_offset_forecast.py": "0cbfdd383f327d1cac972887f2196a0b2681bbb5803c02652d97f6d765ee735f",
    "lab/portable_gpu/dream_offset_ledger.py": "d1faba94ba6678c52f5ad379b0e54cfb8b3eaa986e3947133cbf52fac9ecdd52",
    "lab/portable_gpu/dream_offset_score.py": "450497317a67647df393a7f37b8a87265326363d7404d1865289e50c7a2c0f71",
    "lab/portable_gpu/dream_offset_study.py": "bfb8d55be1e3fe4d791c5c45c8b09b5a202130df6e5478969e3be6db142e0208",
    "lab/portable_gpu/dream_offset_trace.py": "acce96859a3a164bd53c192ea488a405ed1b891c534e05f3225aed9bce4892c3",
    "lab/portable_gpu/dream_offset_worker.py": "830ccefc4d5501b951e1f797f7bdbd533ea2cf5bb10dbf34799652dc402ed487",
    "lab/portable_gpu/dream_output_audit.py": "43e5e9f6162eac7eb0713f38102d63062239cfc8f31a7a6362c5cec5cd9405f3",
    "lab/portable_gpu/dream_output_trace.py": "a85e9f5d6dec4d71d09317d53c7b20e1c4819fe2481fd97233017ceb7c5bf25c",
    "lab/portable_gpu/dream_ownership396_memory.py": "d24d83f2fedae8025d8aeff208ef83e14b3ca5af85ac2e28ecaf01d85054119b",
    "lab/portable_gpu/dream_ownership_archive.py": "7cfed9b98891f6e4b90f0b014064506ce5caa98e918301d5262392d166db17ff",
    "lab/portable_gpu/dream_ownership_book.py": "138249439771b862a7f6ae3a0ae9ba316b6691de6ea03e4645bae5941c90ed67",
    "lab/portable_gpu/dream_ownership_cpu.py": "9e729c81bc8867281d42069e57e7947524d90fbd1703a820381dde3a9c38756d",
    "lab/portable_gpu/dream_ownership_ir.py": "bf9fa3c527e8ae960489ffb2c691136c3df40798cbc2d01898ad9911f945e7bb",
    "lab/portable_gpu/dream_ownership_learn.py": "48d86768a9b061cd1aaf6c608a91e2671eb00f109bd72bdb84f6f8687190fa8a",
    "lab/portable_gpu/dream_ownership_study.py": "7afccdaa6bc76076c211bbcc4826eccd653dbd49375ab7a68af1a3c33ee9cbec",
    "lab/portable_gpu/dream_ownership_verify.py": "38bb85e070c5452e23a8ab45d7aaff12120ddf27cf159f49814bb2e77ee22a07",
    "lab/portable_gpu/dream_ownership_work.py": "67ac83d7faf2cded27494e707ecfc1d560779bb5f35ca5a426a999980b5dcc3c",
    "lab/portable_gpu/dream_ownership_worker.py": "9a1d03fabca230baf708f928319b32cad9fd290168c9f80de6aa652f16c2d2ef",
    "lab/portable_gpu/dream_packed308.py": "123c3778a165a44dec7b757ebce8f6ed97b63eae06c88d66719e37ed30859198",
    "lab/portable_gpu/dream_packet214_worker.py": "ae24bdaedac5a1ac4ae2b8d5b91b892912990c3f395e63174ba77a9fe1fc3d54",
    "lab/portable_gpu/dream_partition409_memory.py": "207f688264bf3175ce924f2553f2261c4152213739ec4ddfc5237222a38ff0d5",
    "lab/portable_gpu/dream_partition_check.py": "ab122345d150662205c2b72382abeb93320ff69a0b2fbcb79f64f4cfeaf8f2af",
    "lab/portable_gpu/dream_partition_design.py": "52c6aa3d4766db0e757333f17ed4a780ad59c8a2114067359747634565b63667",
    "lab/portable_gpu/dream_partition_effects.py": "d46e24fb2c843a8603568b2e6be806329a7987e399c6dcb8daa66fd2c016e714",
    "lab/portable_gpu/dream_partition_followup.py": "b9b700dee2f993e536cbf275b5f6823cc151f7150cb7e6cded56b2bf158ac5ab",
    "lab/portable_gpu/dream_partition_repair_check.py": "9d6ce559d296887a36dc089da061f556ef13935d47882ad5fc5ac0801baf494d",
    "lab/portable_gpu/dream_partition_repair_study.py": "47594f31c1eb5c1bb314e1cdbd0b7ab161dd89eae34a501bca4189605cfa7f57",
    "lab/portable_gpu/dream_partition_repair_worker.py": "201290d70e5db5ae9489465d7e044c981718e9aafce3d782fbcb6d90b177a897",
    "lab/portable_gpu/dream_partition_worker.py": "0a62061ed9b6c3bda5b39656338a6488801bc653cd3a1e99046f6006e10a2997",
    "lab/portable_gpu/dream_prefill_build.py": "c1061074394b1b51d8ba1d5b7572010b190e26848167c5efe927ebc1aab3d11e",
    "lab/portable_gpu/dream_prompt_path.py": "45ba449c455d647595636b7acb19f9f3bcf3bdd83eb7e0aeaada79ac8455d851",
    "lab/portable_gpu/dream_reap115.py": "4744903939918a0414335b27bca7c62046eb0f89177a1f4c1d57c4bf1f8a0f2a",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
    "lab/portable_gpu/dream_route_trace.py": "72e05decc13261e03000be11e2c6bb56e50fd792cf3e40bd8c54174da55f9c67",
    "lab/portable_gpu/dream_router_audit.py": "bb836245d0bf8401fb22af71327b83b78ea1a2d36582ed68441aa4e643f7d7d6",
    "lab/portable_gpu/dream_router_build.py": "518a3b608da9a7c7b30fe0781e5d9d5948ac98a24be42dad30e4233b671d7d5c",
    "lab/portable_gpu/dream_router_panel.py": "b371411afea31bdbb4995b6352d3ff689999acd6d28a2ba1b7878b2503bd20cd",
    "lab/portable_gpu/dream_router_probe.cpp": "29255e4f8fb5308cafd85a88cf217720396936a220a23a0b0189ac42fcdac6da",
    "lab/portable_gpu/dream_router_trace.py": "3480c8b97e38537c0946473f4857d5aa6578c7b02908f14594b6d8aca815d7d9",
    "lab/portable_gpu/dream_router_worker.py": "da720d48ac2cc282dd69fb28bda1e4cbcfea8bbcbc9fd5d9ee4071ad0dc7878d",
    "lab/portable_gpu/dream_sequence_audit.py": "9d02d6acd2a58fd92d830647e526a3c2e7bdb49af52b0b3e351dee6fc607a8b9",
    "lab/portable_gpu/dream_sequence_build.py": "6d51b5558aaa99054d4bff6e46ebade00e58df0e64bfe2c76f941605309e9509",
    "lab/portable_gpu/dream_sequence_probe.cpp": "c43e8325117c54e1095a27e9656ee641f3dcec1ea9f6a7672574d9ae78a5d916",
    "lab/portable_gpu/dream_sequence_trace.py": "c6af10cf0fa5d745e4297b22c64193688f511b7d6a59dfdaef3e9305ddea2328",
    "lab/portable_gpu/dream_serving330.py": "44fb9b71615c1851a500fb79cfb43a71921551553b3af4de0c09410644f1255e",
    "lab/portable_gpu/dream_serving330_worker.py": "6292a95d21ab32cd8440c63b45e16e09ac9827864d61c1d0d10e26ca94c0711d",
    "lab/portable_gpu/dream_serving331.py": "cbce5fa7b705851861a1fce7ce98219bb0fe81cbb49531c453ef3e08933fef9b",
    "lab/portable_gpu/dream_serving331_check.py": "3f259d2c9017c90a483b1a9143c38f0b1d168d459828d280801499b852abc3c8",
    "lab/portable_gpu/dream_serving332.py": "30adf59d8faaea66219fac8113f79fd5287d5184a5da382093db459a4a003a4a",
    "lab/portable_gpu/dream_serving335_memory.py": "b8cd3215cbb8b09a6a037ab6ce87bc1ce4beb109cfc4e5e0a8812e005f7d8e08",
    "lab/portable_gpu/dream_slab366_memory.py": "70b9438ae5a2c269dae7ba6d6cb01beb2e56ada7d0dbaa981727180c9b7a2411",
    "lab/portable_gpu/dream_slab_archive.py": "e47f0db7861f77b23772128fab9ad4c0b49bfd81a5ec7dd74d22a3b406a0ba1c",
    "lab/portable_gpu/dream_slab_cost.py": "30e4e698ad89cea5815ccce66ee485e20717b627e008160a5c88951e54469406",
    "lab/portable_gpu/dream_slab_cpu.py": "4faa73a8157cf70a95c12edb3667b9194d58f0c0d01648f7f867f5a662423949",
    "lab/portable_gpu/dream_slab_curve.py": "f13a884e7406d3d8a1d0eb4e60d5aaa9c49da5e90143e67cb6c52cf79e22410b",
    "lab/portable_gpu/dream_slab_ir.py": "0712003dedc4655f4eeee9c763ef25f54b3f2b1c65849c0037670dce616aada9",
    "lab/portable_gpu/dream_slab_learn.py": "83a40bde724d24ec9b08263ffe8a12b934a7776af208951b8c5a0108dda34199",
    "lab/portable_gpu/dream_slab_study.py": "26643a3c0accf24921de882197d96c4cd524e05297868296b335abe26673ad5f",
    "lab/portable_gpu/dream_slab_verify.py": "d56997261602bb094f8020f254d76175977ee64c71b37bee105614beb442bfc3",
    "lab/portable_gpu/dream_slab_worker.py": "82ada546b9e3244081056cad877fdcbb2d091ffab58ec98ae451a8d081eca109",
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
    "lab/portable_gpu/dream_tail262.py": "998324ba83999a37b4457ecb3059046ed97518f59e6e598061d380fa19f287a7",
    "lab/portable_gpu/dream_vocab376_memory.py": "afcb3c083635e42caf1dae0415335564fd708c1144e4825c8ca2a4599fa74e03",
    "lab/portable_gpu/dream_vocab_archive.py": "0aec57b58d9d2814086eec2d4c47baeffa62767960eb8e00ab011513c6cb0cc0",
    "lab/portable_gpu/dream_vocab_book.py": "f1cdcc9743e4fb73bc90e6bfafe1fa4478938c0137adc22ef786daf93016b357",
    "lab/portable_gpu/dream_vocab_contrasts.py": "bb9ee83d1c74dd852fb8666b123f0f9d02559c5ed07c31646e071509f9670df1",
    "lab/portable_gpu/dream_vocab_cpu.py": "0598cafe3f6e153bc1342421f06ed000ed0f57b6705dffe69a53c6053de5d7a7",
    "lab/portable_gpu/dream_vocab_ir.py": "7f43b7884da891cbc082a10190ac38dab82b2f796a752e8781fc5fbd7144a6c4",
    "lab/portable_gpu/dream_vocab_learn.py": "215b4d2ccc04670d76957b744d1cd5488d4832afb8d60f3fe6ac984b15a7adc9",
    "lab/portable_gpu/dream_vocab_plan.py": "2f610450c03d961aa2367ed20938303794d81bb726469be41f8f5dadc0b46c9f",
    "lab/portable_gpu/dream_vocab_risk.py": "421fa23014186b2f596080feaa70b69332eb375622f2c521ef0a6fcc34ad0c00",
    "lab/portable_gpu/dream_vocab_study.py": "8bd688fb5c181f0a228da54349684b2c26cbdaf217f9c0ff3b921dd3132b9969",
    "lab/portable_gpu/dream_vocab_verify.py": "5f7499d969da2a25ee8e2aa66e36dad65a7fdbc71745e9a32c96fa170e15d306",
    "lab/portable_gpu/dream_vocab_worker.py": "21d20bdbd64d39b06847f81d1f7713963039e5ca681d5bf67a952a1ede7c1517",
    "lab/portable_gpu/dream_worker_cost.py": "7d326c8868d1988c7e4f474a617ce530af76711dba9bae7a7c175e19307722e4",
    "tests/engine/test_arrival_forecast.py": "35bd5fdc01ed93b26d21727efd10194650f56712f584a6df607e4e5c2df7007f",
    "tests/engine/test_arrival_plan.py": "d104afbea95d304a768e3aa6be7834c59d50ed9a55ae087d73ef8148a7e07dac",
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_census337.py": "950e42a1da869617652ae0e3c7005237ea3c70563811ff13e5488f416d7e4cfe",
    "tests/engine/test_dream_colpair.py": "43e7ff6478f4a4bb6d434592529234773b4e5d0e40b64f38c4f92a9828b2d5d7",
    "tests/engine/test_dream_colpair_book.py": "1327e4e2bc23bc7fc3901e5a2fa705d360562a7af3b3a6e1ea04230fdd2dc990",
    "tests/engine/test_dream_colpair_work.py": "4c53cea32c11918072453f6dc7110caf8369a4ab18f815fed755364e50e9cc2a",
    "tests/engine/test_dream_dense_bound.py": "8401b9e6b369e1a2935e26f276ce17e797fb133ce8d089fda9bfab4c19d81b46",
    "tests/engine/test_dream_dense_live.py": "c41bf49e414034a30f3f98ba529529da2df64c1c4f8f882d93a949b6df341c4d",
    "tests/engine/test_dream_dense_williams.py": "c0128fed098d3f2b2ab28f5075a66c163b4a00ddf165aa03010b9345b272674c",
    "tests/engine/test_dream_equal425.py": "6b38924e16ad7bad2a632d12036b070adb8440aad2477099965898dd51a286ac",
    "tests/engine/test_dream_equal429.py": "174cebf718914f5b2a58ded643d8aa52e415278747e3baa69e57f648aa86ab94",
    "tests/engine/test_dream_historical.py": "1e75726e842f5e62aee9a355aa0da5a491912405e8b914c48960b6f1f9066d4d",
    "tests/engine/test_dream_joint_cpu.py": "d9dcb3a22a0bc0bacfac3cb6cc82b237705d61450833ac234f62bbd0258777ef",
    "tests/engine/test_dream_joint_floor.py": "fdc77f8ab899687ca0ca81cdb454ad8772932c5903c21b126b21be1bcc34a550",
    "tests/engine/test_dream_joint_tail_risk.py": "76ed583fc1105603590f43d651416543197216e255af124ae73fb91948e3f14e",
    "tests/engine/test_dream_matrix421.py": "fd99e43548ad7126068ae96bc3d47b601e4190687c1ec0335b30105206290b64",
    "tests/engine/test_dream_offset.py": "3d478fc7530e51db815232378af61f29a30ec56e6f9008d5355e04688819fd51",
    "tests/engine/test_dream_offset_study.py": "d9fd43edab4770ecd3cfb5be2d2c0c1e69130618a5f723c0d8b79a34f1155ec3",
    "tests/engine/test_dream_ownership.py": "95edccb99e50b494045c2b1efa359eef39bd14ce0ef90bba2921b332d7996497",
    "tests/engine/test_dream_ownership_book.py": "23e28c7ffb79523db010a07657f692301e7d7c1d38c6e6bc11d43fc015532293",
    "tests/engine/test_dream_ownership_work.py": "e81d3bccbfd199af7c398461209fbc5d938e95688f5de5c12ed21479e9b7963e",
    "tests/engine/test_dream_prompt_path.py": "9fd5242d99b3a5153427ddbb0fe234cb1e24c3e0d7f24fa429fa7a22469dc8f0",
    "tests/engine/test_dream_serving331.py": "9234d91053dc13a456dd8903ef201f4f21d03829f90534bdee4425155f469555",
    "tests/engine/test_dream_slab.py": "7a8b2462c69bd9e0e01c145887c8a4ff66ab4e2e4cfb43c52178e4b60d806fe3",
    "tests/engine/test_dream_slab_curve.py": "a4ff91deb3ca8f67096334eb01d2479ad73284ef57144ddfb093b0db6d1b9f6d",
    "tests/engine/test_dream_sparse.py": "78fb47d576c509125be782c22f3a45ae7a3d9947f72b3d1de36ae1d3eac688d0",
    "tests/engine/test_dream_sparse_learning.py": "f37be12d4453a74311bc846d825ece9f035dc3823be1c73b05321897a02bb978",
    "tests/engine/test_dream_sparse_pressure.py": "4ca7f5d779c3530cac1483246e737b331bb6b93df76064a22e060fcfe3fd1be6",
    "tests/engine/test_dream_vocab_contrasts.py": "ce95a5513c7c004af20445578d487590879d4cbee6697788aac005af48301fbe",
    "tests/engine/test_dream_vocab_ir.py": "73b4aa35a307e39ad25260d17d0a8f1671bba2fec731f2ab7ee507aa6cf0568d",
    "tests/engine/test_dream_vocab_learn.py": "a8c7df0c3e0ccaa8d198ebb49eb0da94d19c1c1a377c7585db5ed5ab8ec62541",
    "tests/engine/test_dream_vocab_verify.py": "c939c1a86eaa80b922d92f110db93bde59d0d12973fe87de4d0033b5f97a1d20",
    "tests/engine/test_dream_worker_cost.py": "2843ef6f61c73314721356a75b9efd64c5e525062d91949392db098e446378fa",
    "tests/engine/test_engine_deadlines.py": "65c731471502c4673dff7e926e9ebcebb02a96715e8185ec9b4655c5989a9c62",
    "tests/engine/test_matrix_experiment.py": "88f1dec26d9953ef6615b70d0cc745e0c6848a19877b2f65cff71c16abc73ab8",
    "tests/engine/test_partition_effects.py": "465275a45c71d051029bfd6f22de8ec3e6f4803c2c1762d0b6342d53675ac99f",
    "tests/engine/test_partition_probe.py": "21757de4c0322f7893a045a9581f5ac54144792464a7dc94aeacee4624b77ea2",
    "tests/engine/test_partition_reduction.py": "e3148bd719b9065aa9b410ccf292c31fa25416bc92aefa98efd016df62184015",
    "tests/engine/test_partition_repair.py": "983a0a8047bb7f9efcc016db76007b6779bb2ac617e6add623d2ceb002b07741",
    "tests/engine/test_row_reuse.py": "8782d1005b3837f07ca4487ae7d2d233e25774a5f8dc1c6ea9ceec566cb2d11d",
    "tests/engine/test_row_rewrite.py": "f814391c567303bfece929237001ef8f89e3b6bb6e19b00b7e304bbe69c618ae",
    "tests/engine/test_trial_ablation.py": "b7c6bf9f21c35d2c4a56b1450392e6598ad2e96a3a574915ccdb5a8249a458ec",
    "tests/engine/test_trial_book.py": "fa4bf02d792ab80e4372b20c558aa631cf8fd5afa578fdbf2e1ce99ae4aae438",
    "tests/engine/test_trial_coverage.py": "6e9114756a0b0ef8358f9f084fb91315865094760663068fe999887f3aa8f36f",
    "tests/engine/test_trial_curve.py": "374313de281c6ba6708191dd09c73e5b8713872bb96001033aef68e3a4363bb4",
    "tests/engine/test_trial_history.py": "f8e89cf39733a9b4db25fc48f3244b15993c7eb56fb3a0bf26347cbfbeec592d",
    "tests/engine/test_trial_policy.py": "4d16f4470163e6c4e4fb1d2512ea939181a5bd5c6493db2bcf250841722b0c77",
    "tests/engine/test_trial_repeats.py": "e2c283e328d1ca2abbcb9ef0ddd47d3809c217aac47034ccc5b762c0dcbd7c3b",
    "tests/engine/test_trial_risk.py": "c52e91a2952792a2c0d92d89519e89b0ceada800e423d9e9298211baf8b7d16f",
    "tests/engine/test_trial_tree.py": "5792e25456509dc62bed8cb985f0b484555f0d218f422c5126cd6a72fbcd8d27",
}
load = prior.load
same = prior.same
unpack = bridge.trial.unpack


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def compiled_receipt(raw):
    meta = load(raw, "native431")
    need(
        meta["executed"] is False and meta["private"] is True,
        "unexpected archive access",
    )
    pins = dict(load(raw, "source425")["inputs"])
    for kind in ("checked", "release"):
        row = load(raw, "build425-" + kind)["receipt"]
        pins[kind + ".o"] = row["object"]
        pins[kind + ".so"] = row["binary"]
    need(len(pins) == 8 and set(pins) == set(meta["files"]), "native inputs")
    pos = 0
    for name in sorted(pins):
        f = meta["files"][name]
        same(f["sha256"], pins[name])
        need(
            f["base"] == pos and type(f["length"]) is int and f["length"] > 0, "overlap"
        )
        pos += f["length"]
    need(pos == meta["expanded_bytes"] and meta["compressed_bytes"] > 0, "archive size")
    return meta["sha256"]


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    same(sha(raw["account422.json"]), prior.PINS["account422.json"])
    account = load(raw, "account422")
    same(
        [account["launch"], account["release_cents"], account["observed_only"]],
        [False, 0, True],
    )
    need(
        all(
            s["account"]["pods"]
            == s["account"]["safe_cents"]
            == s["account"]["current_usd_h"]
            == 0
            and not s["account"]["final_invoice"]
            and not s["account"]["launch_authorized"]
            for s in account["sweeps"]
        ),
        "cost uncertainty",
    )
    compiled_receipt(raw)
    fixed = load(raw, "count429")
    same(
        [fixed["original"], fixed["changed"], fixed["measurements"]],
        [PINS["score429.py"], PINS["run429.py"], 0],
    )
    need(
        fixed["stamp"]
        < unpack(raw["monitor428-timed.z"])["wave428-timed-0"]["start"]["start"],
        "late header check",
    )
    change = load(raw, "header431")
    same(
        [change["original"], change["changed"]],
        [PINS["run429.py"], PINS["parse431.py"]],
    )
    need(
        raw["run429.py"].count(b"staged426") == 1
        and raw["parse431.py"] == raw["run429.py"].replace(b"staged426", b"staged428"),
        "non-header change",
    )
    same(
        [len(load(raw, "staged426")), len(load(raw, "staged428"))],
        [change["before"], change["actual"]],
    )
    for key, pin in change["inputs"].items():
        if key != "run429.err":
            same(sha(raw[key]), pin)
    update = load(raw, "width431")
    same(update["unchanged"], PINS[TRIAL])
    for key, pin in update["prior"].items():
        same(sha(raw["prior431-" + key]), pin)
    force = unpack(raw["monitor428-timed.z"])
    need(
        update["time"] > change["stamp"] > force["wave428-timed-35"]["end"]["end"],
        "changed receipt order",
    )
    prefix = unpack(raw["monitor428-pre.z"])
    head, *pre = raw["preflight428.log"].decode().splitlines()
    timed = raw["timed428.log"].decode().splitlines()
    same(
        head.split(" ", 3)[:3],
        ["prepared", str(change["actual"]), PINS["plan428.json"]],
    )
    need(
        len(pre) == 30
        and len(timed) == 36
        and change["stamp"]
        > unpack(raw["monitor428-timed.z"])["wave428-timed-35"]["end"]["end"],
        "missing closed workers",
    )
    for line, (kind, i) in zip(pre + timed, bridge.trial.sequence(True), strict=True):
        name = f"wave428-{kind}-{i}"
        doc = (force if kind == "timed" else prefix)[name]["end"]
        block = unpack(raw[name + ".z"])
        same(
            line.split(),
            [
                name,
                str(len(encode(block)) + 1),
                str(doc["receipt"]["elapsed_ns"]),
                str(block["rss_kib"]),
            ],
        )
    frozen = overlap.assemble(raw)
    same(frozen, load(raw, "input431"))
    need(
        frozen["earlier"] == 736 and len(frozen["excluded"]) == 832,
        "overlap exclusion changed",
    )
    methods, paths = teaching.verify(
        raw, unpack(raw["series426.z"]), unpack(raw["series427.z"])
    )
    same(methods, load(raw, "learning427"))
    same(paths, unpack(raw["paths427.z"]))
    need(
        methods["history"] == load(raw, "forecast427")["history"]
        and methods["activation_allowed"]
        is methods["hardware_transfer"]
        is methods["g2"]
        is False,
        "decision changed",
    )
    mutations = sabotage.checked(raw, unpack(raw["monitor428-pre.z"]))
    same(mutations, load(raw, "fault430"))
    need(
        mutations["distinct"] == 25 and mutations["votes"] == 0,
        "missing negative probes",
    )
    result, records = bridge.score.score(raw)
    same(result, load(raw, "attest429"))
    same(records, unpack(raw["series429.z"]))
    need(
        result["timed_waves"] == 1728
        and result["pairs"] == 576
        and result["research_passed"]
        is result["adopt"]
        is result["g2"]
        is result["hardware_transfer"]
        is False,
        "unexpected research promotion",
    )
    file, bounds, directions = bridge.evidence(raw)
    need(file == raw["engine430.json"], "different CPU export")
    same(bounds, load(raw, "attest430"))
    same(directions, unpack(raw["series430.z"]))
    same(bounds["identity"]["observations"], result["records"])
    for split in ("selection", "holdout"):
        need(bounds[split]["directions"] == 288, "dropped directions")
    need(
        bounds["g2"]
        is bounds["actual_cause_proven"]
        is bounds["launch_authorized"]
        is bounds["activation_allowed"]
        is False
        and bounds["watcher_updates"] == bounds["training_updates"] == 0,
        "unauthorized observations",
    )
    cli = load(raw, "interface430")
    same([cli["input_sha256"], cli["result"]], [sha(file), sha(encode(bounds))])
    same([k["exit"] for k in cli["checks"]], [0, 0] + [2] * 10)
    need(
        cli["activation_allowed"]
        is cli["measurement"]
        is cli["stored"]
        is cli["g2"]
        is False,
        "interface writes",
    )
    return (
        parent,
        methods,
        result,
        bounds,
        mutations,
        frozen,
        load(raw, "attest426"),
        load(raw, "attest427"),
        load(raw, "attest424"),
        load(raw, "qualified428"),
    )


def diagnose(results):
    (
        parent,
        methods,
        result,
        bounds,
        mutations,
        frozen,
        fitted,
        validation,
        survey,
        pre,
    ) = results
    all_views = result["views"]["all"]
    conf = result["views"]["55"]["both"]
    intervals = {
        ref: {
            k: v[k]
            for k in (
                "n",
                "strict_time",
                "strict_all",
                "both_orders_all",
                "losses",
                "additional",
                "unchanged_other_work",
            )
        }
        for ref, v in all_views.items()
    }
    plan = bounds["plan"]
    ranked = {
        stage: {
            k: bounds[stage]["bounds"][k]
            for k in (*bridge.stream.FAMILIES, "+".join(bridge.stream.FAMILIES))
        }
        for stage in bridge.stream.SPLITS
    }
    resources = result["resources"]
    need(
        fitted["nominee"] == validation["nominee"] == 1
        and methods["research_advantage"] is False
        and methods["robust"] is methods["calibrated"] is False
        and all(
            v["additional"].get("no_work_removed", 0) >= 6 for v in all_views.values()
        ),
        "unverified learning claim",
    )
    return {
        "identity": sha(encode(INPUTS)),
        "prior": PARENT,
        "trial": PINS[TRIAL],
        "metric_deltas": PINS["series429.z"],
        "level": "cold_cpu_engine_observations_and_matched_operator_interventions",
        "advisory_only": True,
        "measurement_qualified": False,
        "max_proposals": 0,
        "next": "pause",
        "isolated_only": True,
        "device_execution": False,
        "training_labels": 0,
        "production_training_labels": 0,
        "cause_confirmed": False,
        "usd": 0,
        "report": {
            "identity": parent["report"]["identity"],
            "hardware": parent["report"]["hardware"],
            "engine": parent["report"]["engine"],
            "scope": result["scope"],
            "observed_identity": bounds["identity"],
            "program": validation["nominee"],
            "survey_workers": survey["resources"]["workers"],
            "isolated_windows": fitted["samples"] + validation["samples"],
            "isolated_selection": fitted["reports"][0],
            "isolated_confirmation": validation["reports"][0],
            "checked_waveforms": pre["full_correctness"],
            "static_inputs": pre["prompts"],
            "negative_probes": mutations["distinct"],
            "hardware_or_language_transfer": False,
            "exclusion_sha256": frozen["digest"],
            "input_count": len(frozen["excluded"]),
            "engine_workers": resources["workers"],
            "engine_resource_ns": resources["wall_ns"],
            "engine_peak_kib": resources["peak_rss_kib"],
            "engine_windows": result["timed_waves"],
            "engine_time_ns": result["wall_ns"],
            "engine_outputs": result["outputs"],
            "comparisons": intervals,
            "paired_55": conf,
            "all_clocks_and_work_passed": result["research_passed"],
            "forecast": result["forecast"],
            "research_fit_count": 64,
            "selection_count": methods["tasks"],
            "research_advantage": methods["research_advantage"],
            "input_exclusion": PINS["input431.json"],
            "offline_replay": PINS["engine430.json"],
            "native_receipt": PINS["native431.json"],
            "last_account": PINS["account422.json"],
            "new_gpu_actions": 0,
            "controls": ["A_B_AA", "B_A_AA"],
            "production_measurement": None,
        },
        "episodes": [
            {
                "question": "where_is_exact_within_request_reuse_possible",
                "observation": PINS["attest424.json"],
                "hypothesis": PINS["route425.json"],
                "predecessor": INPUTS["attest356.json"],
                "program": PINS["source425.json"],
                "genuine_model_scope": "four_real_blocks_and_output_head",
                "all_arithmetic_replaced": False,
            },
            {
                "question": "does_the_operator_repeat_on_new_input",
                "training": PINS["series426.z"],
                "frozen": PINS["forecast427.json"],
                "measured": PINS["series427.z"],
                "weights": PINS["policy426.bin"],
                "policy_costs": methods["methods"],
                "calibrated": methods["calibrated"],
                "robust": methods["robust"],
                "regret_and_uncertainty": PINS["learning427.json"],
                "paths": PINS["paths427.z"],
                "training_updates": 0,
            },
            {
                "question": "can_it_survive_in_the_cold_engine",
                "controls": PINS["plan428.json"],
                "frozen": PINS["forecast428.json"],
                "eligibility": PINS["qualified428.json"],
                "misses": PINS[TRIAL],
                "signed_labels": PINS["series429.z"],
                "qualified": False,
            },
            {
                "question": "which_measured_work_precedes_late_delivery",
                "precommitment": PINS["freeze430.json"],
                "selection": plan,
                "evidence": PINS["attest430.json"],
                "thresholds": ranked,
                "incremental": {
                    s: bounds[s]["incremental"] for s in bridge.stream.SPLITS
                },
                "assumption": "all_other_times_fixed",
                "not_a_speed_prediction": True,
            },
        ],
        "avoid": [
            "claiming_work_removed_when_no_tile_saved",
            "fitting_the_confirmation_panel",
            "adding_parallel_waits",
            "spending_again_on_the_same_bundle",
            "substituting_isolated_for_service_speed",
            "inheriting_hardware_approval",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "unobserved_prefill_residual",
                    "conditional_engine_losses",
                    "next_component_executable_benefit",
                    "independent_hardware_learning",
                ]
            )
        ),
        "required": "new_testable_intervention_no_transfer_or_rebill",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
