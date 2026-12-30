"""Reconcile both disjoint Q8 screens and separately bound offline learning."""

import sys
from datetime import datetime
from decimal import Decimal
from math import floor

from ironmule import trial_curve
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Study

from . import dream_colpair_archive as archive
from . import dream_colpair_book as portable
from . import dream_colpair_learn as contest
from . import dream_colpair_study as study
from . import dream_colpair_work as diagnostic
from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_vocab376_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "c13a833551dab802edbd74c3caa04e835af320c03d55e99c34f8d1d321969802"
NAME = "colpair386"
FROM = "vocab376"
PREDECESSOR = "lesson376.json"
PRIOR_TRIAL = "attest371.json"
TRIAL = "attest380.json"
MODULES = (
    "colpair386_memory",
    "colpair_archive",
    "colpair_verify",
    "colpair_study",
    "colpair_learn",
    "colpair_book",
    "colpair_work",
    "recall",
    "group_record",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "account384.json": "fe5cc8e868336a747c18b6f55c35cd266a31342d5fe17727ffa4320e97cc0758",
    "attest367.json": "11cc487dc237640673b7c5e12bb7b42297d426d70ec89a358c742759cad66b04",
    "attest375.json": "ec0855161da574c4acba1fe4ef20227f37f24e6a0afea586ec58d6beb66614be",
    "attest378.json": "e65ab2fad38680f185da034ee588df1b574a736f3162a01f5ee0a10e18778e1e",
    "attest380.json": "bce88e8728a4ce231d4e0e5b82df1527bef3007428807cbb6a60d211854350d5",
    "attest381.json": "f532ee702991e822bc46aff6d0d2eb8184cbab03a0ff313d893eb7e34b4b5271",
    "attest382.json": "e73b1e8debdf0f01ca10976c6e2500747f0b7dac88639caae1f365bc7d09378a",
    "attest385.json": "8dadca2357e8b028bb814f1efe678b422c5db4aaf31eb499ca0a79bd2c4e9113",
    "build377-checked.json": "40464194b8204b95f5eb3ea2044c4e0c5e5912036f334d35fe5ba7a1876f27ca",
    "build377-checked.monitor": "396fc6202cca83e11b76b8df8982f7bb6b12391976dea47a163cbf7aa77676dc",
    "build377-release.json": "d9a8fc21beb3877eb4b6b6896edc9d9473cc90c82f773004f56bc2cc3d1af780",
    "build377-release.monitor": "0db1e8a7312b3f44226665d367fd6d7ca4adcae9c426f2602037f97aa580b326",
    "build377.py": "882872b604b42cdb164349eec981db30e5796ec44b527f38afda59cc240e222e",
    "check377.py": "18cda68eb1de5fecd2e17676776fb50985772f69a384c6f85f58fd471aa48999",
    "check385.py": "0a160259a3a95882e2a4c508512afabc0f3e173827aee4c81c24842e9a0d470e",
    "cli383.py": "02dc00bad63ac7f359a5eb0733b5e2a96ae17b425228db2560bd59cad58b5e19",
    "clock382.json": "41ddc15419cf620e650a3baf9915927b094bcea9a6f616d0f43dcd4dd807ec29",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "cpu373.json": "4d2e2c036aedd5240c2fdb5f1e1923f34695e7270db8e1538dd309a4dde2bd5d",
    "cpu382.json": "9c7ed9dee78d1de40f8998112ce9db3df80d2cdda3404b0db07423cf570dc545",
    "curve382.py": "246a3a6740009a4bcddddf2b802d9297c5771195b9fc7ce9bd736babc14936c7",
    "explain382.z": "28478d953e1263afffc4c205dddc0728d431bb8d355f26438f407a8183dc02ed",
    "forecast382.json": "28e7e4376d1ef286bb1536b4c1f52820366db5e99d4312de0e72d27a69b5f4fb",
    "forecast385.json": "823a0bf4bc88487e5097b7acd46c483b6d8b50e2e5dbf35710cae37dd441baba",
    "frozen379.json": "80c9bee0c6ead01fa5e009d78b958b690f4d140eba8ea7df6e1e6fb8fff214c6",
    "gate377.py": "b28eede4a16dc8eed48b60c60f75fdd0e64583f84b715c9f41615a9f56f8ef46",
    "interface383.json": "78dc6c9830cd629fa51bfcd822a6ddc922ce55202f2bc76539ed38780288ee05",
    "launch377.py": "bccc281d933f201e02a54c06297dca420e28125870e5c82b264025254562cfef",
    "lesson376.json": "b048aa1a97dd7348ce37f0c2be71a8fd1fb5e85e59313078da772e89b8466a29",
    "monitor378.z": "e8130602303a81259c97d66dd80efd78d8aaec5ffdeecfb96062eed47406cc19",
    "monitor380.z": "38d644d45d55d2a5aeb0a55127cc47201112e56bc6a8ee7e721b9dcf96609921",
    "mutate378.json": "f20eb36c873b3693fe6d50cd9ccb6a194dcf5af991d4ba0b1466cde1441d1550",
    "mutate380.json": "f20eb36c873b3693fe6d50cd9ccb6a194dcf5af991d4ba0b1466cde1441d1550",
    "paths381.z": "d19f6e6dc2ce7cebede6ac0db610becaf5f1f55ce99645cad7ec354df6a2cff7",
    "plan377.py": "5aa337b9894e85c51d30c54c28b5213562e5fef544f2275fad836d479064230d",
    "plan378.json": "2e4589cf77b147b73e22bea4e77299311b1e79959251738b4e553212800469b1",
    "plan380.json": "858cd308ad4b5ee3c31f7eeb19c1a7fd2d755fffb6e7caf019e0556c013ca269",
    "pre377.md": "f6aa3be2654811b0995b686aa83b8addeb6b168b321997d9983c8253c02321be",
    "pre382.md": "038755cf03aa3e2a1070db1152f1ed0c2e0037813403142a83d6d28beb8e7cc4",
    "pre385.md": "c632faa377e716451ffbb633b5fe3088c8b84b9f173181321bee443d9b647040",
    "prediction379.json": "68f2dbb78766a6ad62b6e8a6299577b915054d25f0e0b5fb6a1978bebb706c59",
    "prior107timed.json": "ddb30b662647220b2f0f7744a7b1f2047db78244f388c5854942aeb4366b028a",
    "programs377.json": "30ed1cd27e8cb7e094cda1864561b71ff5d1c1cba1efb51f404643c67e003395",
    "qualified378.json": "06ba74aa68aa6f3939f5176dd6095f65aacb61deb89270e7ca8f1b5de65cc9de",
    "qualified380.json": "b58d65304c5bca0273c3e947d32467eea1cf0c214887a56cf84ec8234a61afc6",
    "receipts378.json": "2c3ca0932821ca0addfa1ec8f1d372fab32d4b6546240781f4ca986d4061748d",
    "receipts380.json": "f1f8e0bcc1f88cbb97d7d2ae5e7af73c33a9b753af16ffd4e6c6cd278c9928f0",
    "record377.py": "4f7f454069a9fcee2427d015c2aed5a3c09e5b41f26e44be2faddb7cc0a5fbc7",
    "register382.py": "0c278583735c67914428cbfc300c0b7061641deb12ee69e81e7f45db56e3ce1c",
    "registered385.json": "50d922aea8f609d7bf9b07445f38e4057714da81b3d2e12adb7a43d5e4e2c77e",
    "registration382.json": "f01671c3ed7543f1ea6fdc6e767b921ed607b264f85ddc20961d22054f0a4a01",
    "restored377.json": "00f3ff324e54572ed4a693e4895a714780effc63cf9addd240bdb7bed15f1a48",
    "retrospective383.json": "dd1e7e53a3b66899be090c97da9769304c4267fe0e37eed990feecb90cd1204f",
    "score377.py": "b65dc93f4ead766d7d80d9f69a1f6f8bddbdbf324234224b1908461a46b8646c",
    "series375.z": "fd39df62dd0e5ce29cdc84e4095b91b50b3d9de6e080d9b1fd7bff655587629c",
    "series378.z": "894df2cf0e48591dbc89221aa48662e3e0b8706e2532cce579c1d4fa49a205c2",
    "series380.z": "ab5428eaed8b426688b7536f046060c9dcc35202b4b5a907c3c62fc64dafe852",
    "series385.z": "a708fca345b8558c40d83ec269293988ba6ab30379307e6f4d8ea38276d09b3e",
    "source377.json": "7a0b9f91ba1f215be993b4ec8339ff2d9ea3121879b8ec5f27263c4123cb7007",
    "staged377.json": "265cf568800f8e0db40ff235ea87b2cbc9adc90dcf34415d4e5218660ada0893",
    "state379.json": "45c0b9ace73b993bb5d8bfa6d15729098136db788dafac5079245d5eb9e381d0",
    "stricter382.json": "6bdce2e1f77e869c333ffbd9a34f35739a6a54bf4442c55eeeb548db2f0da55d",
    "time377.sh": "17f12c925f531c4690dea50059e627d33010933452ddf2bf6721d83a1921b4dd",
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
    "wave348-stock-0.z": "c7a563b4f78a1fb2f83e925d37a2efbb0766f20aa06e0d36ff7b59e90acea024",
    "wave348-stock-1.z": "c03ee7b88a2ba34b5c6fdbc0ad95ffb16b6de5f0761efd386fff7f9484c679d2",
    "wave348-stock-2.z": "28f086dbc325d6f5f18cee7f917bd1f878aa1e568654ce37d539f69c3213ffe1",
    "wave348-stock-3.z": "f3f6ec3ff8dc6dc13952e7680d9180e39ec068f6482ddeac246285179f5a3342",
    "wave352-stock-0.z": "91f03328354c13a029412c444ca276826f6c832273d79fd85db38083ab06ba79",
    "wave352-stock-1.z": "56bc5ed476033185930355586f767c4568fd5eb2895dd35b218d283af20708a7",
    "wave355-stock-0.z": "2922116c0bc7b71873eedb27908b399c23f02d860a409217454b1929633986ca",
    "wave355-stock-1.z": "43b3c68853a91d01821e6595eee03d4a2f4fb7cfd78127933b928b81f45f26ef",
    "wave355-stock-2.z": "4f2a218bf6b6e2c5f543d0757bc7ea7cf686458e5aafc375b2712c75499a4c27",
    "wave355-stock-3.z": "c8cc0bedf70726bc629317a675ff6e8643e8adb93ac8e26a23d28cd03c1d055d",
    "wave355-stock-4.z": "eef4da079c131633261deefd95beae791c750aaabe646d1d65855fc1df41b906",
    "wave355-stock-5.z": "2befa02e96529e5678cb156001ef28300e529a5f410c036a94f40e53e0ad6733",
    "wave361-stock-0.z": "4be1546c4aaf20a632467f5b76945eb0fa655dfe878309ecd33e17b428d5ec6b",
    "wave361-stock-1.z": "4ef77de39a6343557f774ceb9ae0e13875ea2e7fd3b565d6b56760b15916d53b",
    "wave361-stock-2.z": "151a541745e94e3a9000c702a82af24ec503431c170762c06b27173c4f8fa7be",
    "wave361-stock-3.z": "9863619dd651859d164d8a62b9bba0f7744b34fd5095c8c27122088c0c1eb042",
    "wave363-stock-4.z": "8fd3e9b33940cb7d674b17016382eec4f8e350ef689672f386819bf4c4c39d27",
    "wave363-stock-5.z": "06d6fee55a7364f2ce2a5b01bc6b1b748ce0f69bc82225fd8c11cc2910f50810",
    "wave363-stock-6.z": "53ddcfcb4817388fff0fc209386354817a4b6d647bdba993ce7090f2f1fc69c1",
    "wave363-stock-7.z": "59598185b11b15a0de535e73c742e7cf7045b11ee707c705f0cbd59241a5c209",
    "wave369-stock-0.z": "cf44de6a59552dacc890c31dbc19638c55d351eff061e4728c220317b9341701",
    "wave369-stock-1.z": "fc641dc2b845a90dc7159e8cc56b8b48dc7e3d9ae51d6d3c7806c21d63d7ed5f",
    "wave369-stock-2.z": "88d241f14ca4a1b19aa894cadc5b276d4efb8be838f952479958b82b06cc5694",
    "wave369-stock-3.z": "654570c017fdfd369840cbb8218a36ae8ba251e21903a414e8da7ae5fa5a1387",
    "wave369-stock-4.z": "effff55012d081354cd5978b3edcec4a97a1f83e64460221b695e14cf5fc8397",
    "wave369-stock-5.z": "3cc9e0b7cd88824bfcaff5f4d015c74ec14f4313a635aeb056309f3f7f3683a0",
    "wave369-stock-6.z": "b69bf1e9025393e0b247c2a0f1337192052e9ef7772aec92e464d7fd5b077799",
    "wave369-stock-7.z": "6b99f44b9deacaba5ca315712fd1d6d2bb3b1b9743911e629c181f495b88bf2c",
    "wave371-stock-10.z": "61856a0501c603baf811f1d09abdeeaa1ad555cc909a1ac4c09cc682833206eb",
    "wave371-stock-11.z": "e324b3a1ff597176978203d3458293adb4cddde7443c516fa3831e222565f834",
    "wave371-stock-12.z": "90ee129ac117150dd6c14cef504a2dc7fc91e4c52214d286d621a087eceb4555",
    "wave371-stock-13.z": "8cbfdec5dee480a7d45f13f7798cde8bf151cde2962768ced071b19e18b40661",
    "wave371-stock-14.z": "a331e0beaf37f973378d6f95d036f27a64f610965011c0949cb2489764e167c1",
    "wave371-stock-15.z": "706fa87de8145d22e096d5fa584c3b43f6ba337ef87a52103903062e3118b485",
    "wave371-stock-8.z": "e5b27aa6c4696a83d668805fd0ea097bec20a68f467cfdfb748fd7be20dd8147",
    "wave371-stock-9.z": "e4d9c13b05d77de886b249776527fba28d12250715ccc663683d1e8aa9d599aa",
    "wave378-checked-0.z": "9c521f9bd04e8ee41f17c8aa734ab8a27c2ecab9027c0f9c36bcd50511f78ad6",
    "wave378-checked-1.z": "c7a1fe250bc38eb463ecf3356f51f0d401494e00e24f063d944c26e03d7ecdb8",
    "wave378-checked-2.z": "31b67c23a6dbe3ba55a9db319921cfb38cb19077ffe1deca6f6716caced22aa2",
    "wave378-checked-3.z": "70b2b37c19b27ae821ecaeeb618d65e10c1f52a36a4d6bf7e430c8cf2d11957a",
    "wave378-exact-0.z": "f3527eec4b73cf62a5ba9e719776dcd75fda9a44903f026c5e20d67102d2683a",
    "wave378-exact-1.z": "5379b8d989efe37b1034af8fe0e2c22ff2afd8f37fd6d5f4e65cd126858bcd4d",
    "wave378-exact-2.z": "e2d7ecf53994a0431dfd50020cc69dcf48fe9ce69434d47887d4208a98e1213f",
    "wave378-exact-3.z": "3e25868820e9bb705490735c6973498d78f1656d60fc7e33cd8e02d2fadac888",
    "wave378-parent-0.z": "a24717bddf0260b0581113e2c185c06b711e3d7a79f29b54a0ffcbbd623c4604",
    "wave378-parent-1.z": "a3610db4d2806a6e912cba7e58b37c7c7f9385b989a7a61045331dd9947d0e28",
    "wave378-parent-2.z": "33afd46d756e1148dcdd3078e96400c357ca7e479dfa5eab72307ad8486cf265",
    "wave378-parent-3.z": "83269c6bc72732622a637a14544296beb4ef38df3873a28b3eaeff43974c6e67",
    "wave378-stock-0.z": "c4800252db69c17302a8bd7a74b174c7d6d0bd4b2ca9666201da1e15665c8784",
    "wave378-stock-1.z": "4d17155f67d40686b4f8b999b31f564ee4d2d867abd5c431c99c01d53035eccc",
    "wave378-stock-2.z": "d6d3ed7156bfe032818d90577e577361f3533745528637527178c1b3a3c7bfd8",
    "wave378-stock-3.z": "e20dd81e04fb7b7ab16937c9494bb03a0c1f1104e03227cf62541e7a5a0a607c",
    "wave378-timed-0.z": "9d7947a45bc282f0300e60145bfe0960fb48fb9998a73d957cb88c39b9591b1a",
    "wave378-timed-1.z": "eaea7b7db7f236707198af2f9d6cb9e95304bcf0d1e1c892212e1641188173c2",
    "wave378-timed-2.z": "df14094a5b240d99dda37bfe089fb28cafbca2cbf0c88863da8e713f71aac288",
    "wave378-timed-3.z": "9a272ae40241b78ba0389156795e2b318c0434a7cbabbbd3cbbad2255a965fae",
    "wave380-checked-4.z": "afb0352866b5cf7f38da1bfa3404d1569432f8f1422436e99724566d2c1d8ab5",
    "wave380-checked-5.z": "1f1cec875966e684770de568c78b9b0a354068f23b9dbcb6af9c160a73b15ad8",
    "wave380-checked-6.z": "842bd0199cab2b218288ee5ce023bcece4ff095baeed63a07b9f4304395fa4b0",
    "wave380-checked-7.z": "3c595f0c79c8e070502d9ba50c800084a19ef1cdd2d176fcbf6757fe8941e63e",
    "wave380-exact-4.z": "71854b0e6e286081366297deb17bae6868c2df227ab8409002ff9005a807fa24",
    "wave380-exact-5.z": "7aaec58ddda3f418024274b68b2284ba35944607b37f2e98b025b8f2d401f88f",
    "wave380-exact-6.z": "e37fd000e05ce917ff4a9cb130090df9d3d1c3387faedb441af7d7cf3daa8e53",
    "wave380-exact-7.z": "87070f63fc679155447817b722407beab65cf28cb083aaee300333c871f200a9",
    "wave380-parent-4.z": "8c98c9c8b6688fb7f7d2da6ac15c82ed2e0d6a641f63922e1fa9b863658e9bd7",
    "wave380-parent-5.z": "87dd440ba592c3e31050663300cb81f6c78d9ec45b9d4cba2ef16415fb914879",
    "wave380-parent-6.z": "e74e42faa7dcead72b18789a70777305cee6d9c946c8ccd4a40bb8c18a32987a",
    "wave380-parent-7.z": "29c992545aa1c6da894fb99868eadb5c2504480e301be9dcf57fe48a867d41be",
    "wave380-stock-4.z": "b7bdadddb6955fee00abbf3d08ed09d79b1b43e8ae1588b17cadfafd682ecb34",
    "wave380-stock-5.z": "09324da4bbd82ca32fbaaeb8c8aacb692f3d64a168d34c65bdebe47c8332907a",
    "wave380-stock-6.z": "101afee4db5a2710cca4fd0ebe3b65402005ab692cbf17e4f639913ab40bd4b6",
    "wave380-stock-7.z": "245df253e46b4fb3d2dfd66636ea62da53b704632d2ed13074cab3377cd2a38e",
    "wave380-timed-4.z": "4c87e18c52c779737255e38be6c1fdbf12e38ac572671ee35325db5beb2ec6ad",
    "wave380-timed-5.z": "e549eed6b4ff35f96a7d6faf1b6ab3846af597982c14634883a6bd2c80474181",
    "wave380-timed-6.z": "94086a9618a2f8ef5d6555bc1552748d745661d205a4bce2979463eb3751f98c",
    "wave380-timed-7.z": "5d06028b655f0db845e6199bf581163d256020b2f3833841603060b3fabcfad7",
    "work385.py": "e4006239bcf2c55f3fb35f48b37ed579901fd5acd86146e4b1db639f5a883d3e",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/trial_book.py": "de61a3a078f5478f42fb3e7670a0be5e44d44455a40392b62f4f822b7aa0fecb",
    "ironmule/trial_coverage.py": "224fe900a44153fb98bd9570ea2af1198ede0ac85846366b6a8f806670a3bb0c",
    "ironmule/trial_curve.py": "340fdb7b701a37924aee1ad78a5b2c1ca8177f6262875869b3f0f6cf5c5d2a3f",
    "ironmule/trial_evidence.py": "03c2f2a108b98130b95d8715edfba6aa5297d89d84403f74163bf27c7f2990e5",
    "ironmule/trial_history.py": "245dc35fccd4dffc50af57b91b410c7ff5fcd8f52cc927c9a4cc6efadcca136b",
    "ironmule/trial_policy.py": "d48eb4e43f6ad5bff9f131026eb703b2168f997a8307c3ed5626821398f63b83",
    "ironmule/trial_replay.py": "f186ca6faa174adfb25b6fb6ebc79ee456995bdb04ef3b57ad05c0a1aefc1681",
    "ironmule/trial_risk.py": "2a73266d5edf71a832a3a75d7bac4b2e8f16da0387eacd17d126cc8521f7d375",
    "ironmule/trial_tree.py": "69f50c304e8c04f25b936d717fd8c6e2a7c1151f8e2dac8e7726f7140f5c71b9",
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
    "lab/portable_gpu/dream_joint359_memory.py": "6ddc7b53b523f6ed33520e6d9c8d7d60f8c49db60008e4239b21af4285cda9ea",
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
    "lab/portable_gpu/dream_prompt_path.py": "45ba449c455d647595636b7acb19f9f3bcf3bdd83eb7e0aeaada79ac8455d851",
    "lab/portable_gpu/dream_reap115.py": "4744903939918a0414335b27bca7c62046eb0f89177a1f4c1d57c4bf1f8a0f2a",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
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
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_census337.py": "950e42a1da869617652ae0e3c7005237ea3c70563811ff13e5488f416d7e4cfe",
    "tests/engine/test_dream_colpair.py": "43e7ff6478f4a4bb6d434592529234773b4e5d0e40b64f38c4f92a9828b2d5d7",
    "tests/engine/test_dream_colpair_book.py": "60355dcdecf83229480dfa7fbc3aeb39ba79e2bd094e6d22727d9fd07a2d009e",
    "tests/engine/test_dream_colpair_work.py": "2924b2eec79fb2dc8211232982fe2a3015e5f951241a0ca70639711af56e16e4",
    "tests/engine/test_dream_dense_bound.py": "8401b9e6b369e1a2935e26f276ce17e797fb133ce8d089fda9bfab4c19d81b46",
    "tests/engine/test_dream_dense_live.py": "c41bf49e414034a30f3f98ba529529da2df64c1c4f8f882d93a949b6df341c4d",
    "tests/engine/test_dream_dense_williams.py": "c0128fed098d3f2b2ab28f5075a66c163b4a00ddf165aa03010b9345b272674c",
    "tests/engine/test_dream_joint_cpu.py": "d9dcb3a22a0bc0bacfac3cb6cc82b237705d61450833ac234f62bbd0258777ef",
    "tests/engine/test_dream_joint_floor.py": "fdc77f8ab899687ca0ca81cdb454ad8772932c5903c21b126b21be1bcc34a550",
    "tests/engine/test_dream_joint_tail_risk.py": "76ed583fc1105603590f43d651416543197216e255af124ae73fb91948e3f14e",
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
    "tests/engine/test_trial_book.py": "fa4bf02d792ab80e4372b20c558aa631cf8fd5afa578fdbf2e1ce99ae4aae438",
    "tests/engine/test_trial_coverage.py": "6e9114756a0b0ef8358f9f084fb91315865094760663068fe999887f3aa8f36f",
    "tests/engine/test_trial_curve.py": "490c03e60e0d4c80524a3180a70da4f4a0bfc637973daff82acdb3a3d0a7abb4",
    "tests/engine/test_trial_history.py": "f8e89cf39733a9b4db25fc48f3244b15993c7eb56fb3a0bf26347cbfbeec592d",
    "tests/engine/test_trial_policy.py": "4d16f4470163e6c4e4fb1d2512ea939181a5bd5c6493db2bcf250841722b0c77",
    "tests/engine/test_trial_risk.py": "c52e91a2952792a2c0d92d89519e89b0ceada800e423d9e9298211baf8b7d16f",
    "tests/engine/test_trial_tree.py": "5792e25456509dc62bed8cb985f0b484555f0d218f422c5126cd6a72fbcd8d27",
}
load = archive.load
same = archive.same
unpack = archive.audit.unpack


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def frozen(raw):
    saved = load(raw, "restored377")
    first = load(raw, "plan378")
    second = load(raw, "plan380")
    decision = load(raw, "frozen379")
    book = load(raw, "registration382")
    work = load(raw, "registered385")
    need(
        PINS["plan378.json"]
        == "2e4589cf77b147b73e22bea4e77299311b1e79959251738b4e553212800469b1"
        and PINS["plan380.json"]
        == "858cd308ad4b5ee3c31f7eeb19c1a7fd2d755fffb6e7caf019e0556c013ca269"
        and PINS["account347.json"] == prior.PINS["account347.json"]
        and first["stamp"]
        < load(raw, "qualified378")["stamp"]
        < book["stamp"]
        < decision["stamp"]
        < second["stamp"]
        < unpack(raw["monitor380.z"])["wave380-stock-4"]["start"]["start"]
        < work["stamp"]
        < load(raw, "qualified380")["stamp"]
        < unpack(raw["monitor380.z"])["wave380-timed-4"]["start"]["start"],
        "invalid prospective trace",
    )
    same(first["frozen"], second["frozen"])
    same(first["rules"], second["rules"])
    for k in (
        "account347.json",
        "cpu373.json",
        "attest367.json",
        "attest375.json",
        "series375.z",
    ):
        same(PINS[k], prior.PINS[k])
    need(
        book["spec"] == PINS["pre382.md"]
        and book["file"] == PINS["forecast382.json"]
        and book["program"] == PINS["register382.py"]
        and book["plan"] == PINS["plan378.json"]
        and book["results"] == PINS["attest378.json"]
        and book["elapsed_ns"] > 0
        and not book["adopt"]
        and not book["g2"]
        and all(OTHER[k] == v for k, v in book["pinned"].items())
        and len(book["pinned"]) == 4,
        "incomplete learning commitment",
    )
    need(
        PINS["registered385.json"]
        == "50d922aea8f609d7bf9b07445f38e4057714da81b3d2e12adb7a43d5e4e2c77e"
        and work["source"] == OTHER["lab/portable_gpu/dream_colpair_work.py"]
        and not work["timed"]
        and not work["adopt"]
        and work["forecast"] == PINS["forecast385.json"]
        and work["cost"] > 0
        and all(PINS[k] == v for k, v in work["basis"].items()),
        "uncommitted diagnostics",
    )
    need(
        saved["identity"]
        and not saved["launch"]
        and saved["entries"] == 363
        and saved["artifacts"] == 1949
        and saved["lesson"] == PARENT
        and saved["count"] == 225
        and saved["size"] == 88637440,
        "unknown study predecessor",
    )
    for v in (378, 380):
        expected = {f"worker_{j}": 48 for j in range(15)}
        expected.update(
            missing_call=48,
            duplicate_call=48,
            missing_interval=48,
            missing_witness=48,
            changed_graph_arm=48,
            different_matrix=8,
            reused_prompt=1,
        )
        same(
            load(raw, f"mutate{v}"),
            {"observed": 969, "rejected": expected, "adopt": False},
        )


def acquisition(raw, revision, trained=None):
    q, history, values, usage = archive.evidence(
        raw, revision, PINS[f"plan{revision}.json"], True, trained=trained
    )
    same(load(raw, f"receipts{revision}"), {"criteria": q, "resources": usage})
    score, series = study.screen(values, forward=revision == 380)
    same(score, load(raw, f"attest{revision}"))
    same(series, unpack(raw[f"series{revision}.z"]))
    need(
        len(study.response(score)) == 128
        and score["windows"] == 2688
        and not score["adopt"]
        and score["measured_ns"]
        < score["acquisition_ns"]
        < usage["process_wall_ns"] - usage["preflight_ns"],
        "incomplete acquisition",
    )
    return score, history, q["checked"], usage, values, series


def _strip(doc):
    return {
        k: v
        for k, v in doc.items()
        if k not in ("start", "finish", "as_of", "as_of_utc")
    }


def _stamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    same(dt.strftime("%Y-%m-%dT%H:%M:%SZ"), value)
    return int(dt.timestamp())


def finance(raw):
    old = load(raw, "account347")
    updated = load(raw, "account384")
    same(
        _strip(old) | {"sweeps": [], "events": []},
        _strip(updated) | {"sweeps": [], "events": []},
    )
    need(
        len(updated["sweeps"]) == len(updated["events"]) == 2
        and updated["observed_only"]
        and not updated["launch"]
        and updated["release_cents"] == 0,
        "invalid ledger comparison",
    )
    end = _stamp(old["events"][-1]["as_of"])
    for sweep, event in zip(updated["sweeps"], updated["events"], strict=True):
        expected = old["sweeps"][-1]
        account = sweep["account"]
        same(_strip(event), _strip(old["events"][-1]))
        same(
            _strip(sweep) | {"account": _strip(account)},
            _strip(expected) | {"account": _strip(expected["account"])},
        )
        need(
            end + 300
            <= _stamp(sweep["start"])
            <= _stamp(account["as_of_utc"])
            <= _stamp(sweep["finish"])
            <= _stamp(event["as_of"]),
            "stale closure evidence",
        )
        end = _stamp(event["as_of"])
        need(
            account["closed"] == 48
            and not account["reservation_active"]
            and account["pods"]
            == account["pending"]
            == account["local_pending"]
            == account["current_usd_h"]
            == 0
            and not account["launch_authorized"]
            and not account["final_invoice"]
            and account["release_cents"] == account["safe_cents"] == 0
            and floor(100 * Decimal(account["balance_usd"])) - 545 - 391 - 16 - 16 - 15
            == -1,
            "unconfirmed balance",
        )
    return PINS["account384.json"]


def _product(raw, base, forward):
    frozen = portable.commit(raw, base)
    registered = load(raw, "registration382")
    need(registered["sha256"] == sha(encode(frozen)), "altered prospective study")
    same(frozen, load(raw, "forecast382"))
    measured, strict = portable.dataset(raw, {378: base, 380: forward})
    same(strict, load(raw, "stricter382"))
    need(measured.dump() == raw["cpu382.json"], "different CPU record")
    report, paths = portable.compare(measured, frozen, registered["sha256"])
    same(report, load(raw, "attest382"))
    same(paths, unpack(raw["explain382.z"]))
    earlier = Study.restore(raw["cpu373.json"], PINS["cpu373.json"])
    plan = trial_curve.freeze(
        earlier.history(), tuple(p.task for p in earlier.validation)
    )
    regression, _ = trial_curve.evaluate(earlier, plan, sha(encode(plan)))
    same(regression, load(raw, "retrospective383"))
    info = load(raw, "interface383")
    need(
        info["verified"] == 7
        and info["analysis_ns"] > 0
        and not info["measurement"]
        and not info["adopt"]
        and not info["g2"],
        "unexpected production change",
    )
    for key, v, ref in (("current", 382, report), ("regression", 373, regression)):
        item = info[key]
        steps = item["processes"]
        errors = (
            ["wrong_digest", "only_favorable_prefix", "tip_from_other_study"]
            if key == "current"
            else []
        )
        same([s["case"] for s in steps], ["fresh", "reopened", *errors])
        same([s["exit"] for s in steps], [0, 0, *([2] * len(errors))])
        need(
            all(s["clock_ns"] > 0 for s in steps)
            and not item["stored"]
            and item["dataset"] == PINS[f"cpu{v}.json"]
            and item["result"] == sha(encode(ref)),
            "CLI mismatch",
        )
    return report


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    frozen(raw)
    finance(raw)
    train, history, checked, cost, base, calibration = acquisition(raw, 378)
    hardware, design = archive.identities(raw)
    nomination, state = contest.freeze(train, hardware, design)
    same(nomination, load(raw, "prediction379"))
    same(state, load(raw, "state379"))
    test, _, valid, timed, forward, repeated = acquisition(raw, 380, history)
    need(
        cost["end_ns"]
        < load(raw, "registration382")["stamp"]
        < load(raw, "frozen379")["stamp"]
        and checked["weights"] == valid["weights"]
        and checked["operands"] != valid["operands"],
        "unmatched operands or premature replay",
    )
    result, events = contest.replay(train, test, nomination, state)
    same(result, load(raw, "attest381"))
    same(events, unpack(raw["paths381.z"]))
    learning = _product(raw, base, forward)
    overhead, detail = diagnostic.evaluate(raw, load(raw, "forecast385"))
    same(overhead, load(raw, "attest385"))
    same(detail, unpack(raw["series385.z"]))
    need(len(calibration) == len(repeated) == 448, "incomplete layers")
    return (
        parent,
        train,
        test,
        nomination,
        result,
        checked,
        valid,
        cost,
        timed,
        learning,
        overhead,
    )


def diagnose(results):
    (
        parent,
        train,
        test,
        choice,
        contest_result,
        check,
        valid,
        cost,
        timed,
        learning,
        overhead,
    ) = results

    def observed(score):
        measurements = []
        for k in ("0", "1"):
            shape = score["shapes"][k]
            measurements.append(
                {
                    "projection": [shape["input"], shape["output"]],
                    "contrasts": shape["contrasts"],
                    "programs": {a: v["all"] for a, v in shape["programs"].items()},
                    "selection": shape["discovery"],
                }
            )
        return measurements

    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "isolated_q8_real_cpu_projections_and_offline_learning",
        "episodes": [
            {
                "observation": PINS["attest375.json"],
                "question": "reduce_small_dense_body_cost",
                "condition": PINS["attest367.json"],
                "hypothesis": "reuse_weight_rows_across_two_input_positions",
                "alternative": "use_a_distinct_retention_policy_for_activations",
                "intervention": PINS["programs377.json"],
                "code": PINS["source377.json"],
                "ablation": PINS["attest385.json"],
                "switches": PINS["series385.z"],
                "training": PINS["series378.z"],
                "forward": PINS["series380.z"],
                "frozen_candidate": choice["nominated"],
                "observed": observed(test),
                "vetoed_cases": contest_result["vetoed_cases"],
            },
            {
                "hypothesis": "deleting_one_training_width_protects_next_choice",
                "forecast": PINS["prediction379.json"],
                "observed": PINS["attest381.json"],
                "action_by_action": PINS["paths381.z"],
                "decision": contest_result["decision"],
                "replicate_coverage": contest_result["replicate_coverage"],
            },
            {
                "hypothesis": "more_history_improves_cold_and_half_history_decisions",
                "predictions": PINS["forecast382.json"],
                "observed": PINS["attest382.json"],
                "signed_errors": PINS["explain382.z"],
                "regression": PINS["retrospective383.json"],
                "comparison": learning["comparison"],
                "approved_for_replication": learning["history_helped"],
                "previous_outcomes": PINS["cpu373.json"],
                "restart": PINS["interface383.json"],
            },
            {
                "hypothesis": "nearby_widths_predict_unsampled_layers",
                "forecast": PINS["forecast385.json"],
                "observed": overhead["comparison"]["all"],
                "work": PINS["series385.z"],
                "effect": overhead["impact"],
            },
        ],
        "report": {
            "identity": parent["report"]["identity"],
            "hardware": choice["hardware"],
            "design": choice["design"],
            "resource": [cost, timed],
            "n_windows": train["windows"] + test["windows"],
            "operator_ns": [train["measured_ns"], test["measured_ns"]],
            "acquisition_ns": [train["acquisition_ns"], test["acquisition_ns"]],
            "operations": observed(train),
            "checks": [check, valid],
            "controls": 2,
            "orders": 2,
            "mutations": 1938,
            "selection": choice["choice"],
            "search": contest_result["pooled"],
            "forecast": choice["nominated"],
            "eligible_for_research": contest_result["separate_engine_screen"],
            "strategy": contest_result["decision"],
            "portable_replay": PINS["cpu382.json"],
            "account": PINS["account384.json"],
            "new_gpu_actions": 0,
        },
        "avoid": [
            "load_another_devices_state",
            "select_from_holdout",
            "train_on_validation",
            "rank_using_incomplete_calls",
            "equate_residual_with_idle_time",
        ],
        "unresolved": list(
            dict.fromkeys(
                [*parent["unresolved"], "input_pair_service_gain", "residual_cause"]
            )
        ),
        "training_labels": choice["labels"],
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
