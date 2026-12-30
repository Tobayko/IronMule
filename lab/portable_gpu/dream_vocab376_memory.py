"""Rebuild two isolated Q6 studies, the purchased responses and their clock evidence."""

import sys

from ironmule import trial_book
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Study

from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_prompt_path as critical
from . import dream_slab366_memory as prior
from . import dream_slab_cost as previous
from . import dream_vocab_archive as archive
from . import dream_vocab_book as portable
from . import dream_vocab_contrasts as effects
from . import dream_vocab_learn as contest
from . import dream_vocab_risk as pressure
from . import dream_vocab_study as study
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "bdddfdbb26df898d80f5539f9fb4a5b3d9637d2b30175baa290c9520fe1d86b6"
NAME = "vocab376"
FROM = "slab366"
PREDECESSOR = "lesson366.json"
PRIOR_TRIAL = "attest363.json"
TRIAL = "attest371.json"
MODULES = (
    "vocab376_memory",
    "vocab_archive",
    "vocab_verify",
    "vocab_study",
    "vocab_learn",
    "vocab_book",
    "prompt_path",
    "recall",
    "group_record",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "attest364.json": "3767e7992f16ba95030cd7e5669caa417cadd8fb9edee15af60241d2dda59c26",
    "attest367.json": "11cc487dc237640673b7c5e12bb7b42297d426d70ec89a358c742759cad66b04",
    "attest369.json": "2a10c129ab30b95886b7f79415ab8e22f78dde952ab38ac9c0169e4c061212e4",
    "attest371.json": "0e64022ef898aac5794faf1696b90a6f2263d9bc1c44c7d191b9268fa165790e",
    "attest372.json": "a7ecc5632f670177243681487c4eeb67d3ad6ecc606471deafeb7149fcae2dd0",
    "attest372b.json": "6eeeacc7226e25f22d9587ea9019eb8c85960a202b72fb0554c4c10c20655583",
    "attest373.json": "3c71f5c8f5e06d73cbee0a7ca59226e1ab8cf74105066ad2b63e9a89e2bb5c29",
    "attest374.json": "f150932a8473a61ed81b630d30a4d3bdf37e37ee044a01e4867cf313c68570ff",
    "attest375.json": "ec0855161da574c4acba1fe4ef20227f37f24e6a0afea586ec58d6beb66614be",
    "build368-checked.json": "b943a45c1a111c1285df84b47a23ca2cff1d015fe5f7d05ae32b7aed796769cb",
    "build368-checked.monitor": "29ce91adc679e9669114e1e7fc7b1cdb36222e452adee713958646159424afda",
    "build368-release.json": "b8a0edc0f849c82329d29265679c1e06782ddc278ee31368d7c71185fba9251b",
    "build368-release.monitor": "2d48ee060baae52849f97d2bb58086f59b36f580332e5d4261f0302a441cbf9d",
    "build368.py": "b727ae9d084d69dba96247b38c8e88f2a766970a9eaf2952b5666ec14463aeb5",
    "check368.py": "89ddd806191a822d9f79fa9ca13c8ae77aaac8dbf9d32e4c771d6c6084b2e45a",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "cost367.py": "225ab5265360d6a4dfad8dc42120a4117a869af07d8da3a4a8d9ead9cf6c488e",
    "cpu373.json": "4d2e2c036aedd5240c2fdb5f1e1923f34695e7270db8e1538dd309a4dde2bd5d",
    "frozen370.json": "7b154dcdd7d65a19dc086d6b62e6053bb1445bd787cf21d24109969270717de9",
    "gate368.py": "fe231aff55c6b950de51e715fa8b3c788245896e5dd690cdf0c0319fb426c93d",
    "intent370b.md": "e7f1c9df6802763d7012c15c86295e0fed986b3ca87590162ac0e8f7f6481a32",
    "intent374.md": "a546b634b9dc18ff7ebdb13e5ea45abd47a241bf3f076d018dd6c5695d5fbef9",
    "launch368.py": "c34a39d11629a9bd6d3ff8e609a22e1b437f0a26484d79c89e11b9e8bed0b296",
    "lesson366.json": "582f29864be1a308071fab1d8b23b2cee53690067af4b1c9172661bcb4ff1e2b",
    "monitor369.z": "71836b0340a8723f0e57339d0f9e25f1ed29ecd8bfaf9ae176ada6f61e0f6791",
    "monitor371.z": "96d19424d568c3112997e08973b48fee91878568c51a22c89502e6da44935d63",
    "mutate369.json": "aa8cfba9a34987a674ec297ae5b355fc68b14ecd009d661009c554df63f9b655",
    "mutate371.json": "aa8cfba9a34987a674ec297ae5b355fc68b14ecd009d661009c554df63f9b655",
    "observer370b.json": "3b1473943426efed19231280cde97ae0754881838cf29f5ec15d9ee9df212cd9",
    "observer370b.py": "bcbfaad1074f06f7cf53dcbf6e94b3a78a4c438c7fab837f6ed0f574d2f45002",
    "orders372b.z": "e7decf5ef8662cb11dbc2ca9471dd54a16c0084487a5dbac37a7724fe82e084c",
    "path375.py": "f91af114a79268f87db8cc77da68e9b005e70f6ccba50162fe79050c8ad7bacf",
    "paths372.z": "efc76049e68187df8315838d3d271853c1932a96de268fe85b8262760bd5119d",
    "plan368.py": "5768c23c468bc96a14bd498b0a23605def030a95e4e26a4ee27e9c524f8f9fa1",
    "plan369.json": "53236967e1c0993a9fe70d484e2a699a3eca5727335a9ff8cbb0dcd8898ded05",
    "plan371.json": "973a4c2dbaeed93c9c255cfa2a95ca9220b5dc5f5e000ca0cd73eafd085cf622",
    "pre367.md": "fcc98d4a595b4a4e0993123b65880d51b237c3a15ac21d4b5a526c4a55441c62",
    "pre368.md": "2e8cc3dcd6e8ff16f3bb411105b76edc4cff7545e7d1bfb3b7a3c8b577cce8ef",
    "pre374.sha256": "fed263a1cdb56cbeb73a61918705b94c00cf52654aa06f31c6bcc94b4f6184a8",
    "prediction370.json": "98cd0df40acc6d37bf478da107bfc090cd4e88113e2e11b3d23335c705623710",
    "prior107comparison.json": "47f42d8d81e96655b129ec87e7dbb1dd36847eef5c45308bdabca16d917bef5b",
    "prior107lesson.json": "b7e2fb13c4889a0b70fc8c3a32d97a51e24230022037c20056c24b8ae24b7bea",
    "prior107plan.json": "c2b31ca502642c456997d37eab6405e2c00be3a9bac1a6ec2f4d9626d40b6220",
    "prior107timed.json": "ddb30b662647220b2f0f7744a7b1f2047db78244f388c5854942aeb4366b028a",
    "product373.json": "c2edf64c2906664b6f03be5c73687b39fcf2edf6c557dc261e937fbe9f8f0c04",
    "programs368.json": "b6582b69ab7712a2e232b5a76742644cf5f07cfaaccf2fa463afebfd550f41c2",
    "protocol369.md": "9ab3b673d49605b90d11e546ac3caee9a504dcb5e7ebd47226a7685e2d9cafd5",
    "qualified369.json": "e71da7d3706ecaffd4f98c3e69170771e149f5783c1d9f89fc53c8bb4a501c10",
    "qualified371.json": "0aa906e99883a87f5052c355fa4ac0e2310dd283142a63044dc4b6d2bd144def",
    "receipts369.json": "02e9448f79044540bb0c50dffa5ce5a8eba2f7688d982f3aafba506bc480774c",
    "receipts371.json": "d4a1aaa21e7ec1a5f95e41a0221a5627e2557fa577c2ca7535e3c54f142faa50",
    "record368.py": "56f4ed4dc7140590c43455912733e2fe7efd3aaa74b3699a6a81439918acb607",
    "registered370b.py": "694a1a17ede988ce3cda8998c8aa1e2bf1c09a0a7fa40a9f9d1f2437b93e985d",
    "replay373.py": "7902a1d29eb20ea6556b6d224f9f60b6b00415b196ac7ef34ef49479df438e06",
    "restored367.json": "0003137b0eb522c2023936712e04a5d72ef21bdc915e6d00747f720ac196fed1",
    "risk370b.z": "410a7fc99f40e6420915b4c00c04de6ef7319888a82781fb32a969246b9e31e2",
    "score368.py": "2b081d14c06724fb9ada4cc34d36850e486aec7a016344ec88254dc2fd6f213c",
    "series361.z": "a8464378b89e693f8f29c242e6c3ccfdc560a07ade2dc0fc35b8b5e3fc99f0dd",
    "series363.z": "e547e78a1316e820dcb33f8efe1f6647d5c8853ee0458804d3a5c1edd6a8b880",
    "series367.z": "ac8fb3b1dee046f367040046bd9826771cbd3d09d52d6079bfbb6d44ff5d8e2d",
    "series369.z": "2e853e161ce8fba3797dbea04aa406be4cc5b1a902e9348ab446ac9c71322f35",
    "series371.z": "c7fedeabb7bc717fb93a7360844ac9c283cdfaa818f19e2747e8141e8fc66bb6",
    "series374.z": "d3ca53b0b60ec5fcaca8511387ce75a236c85f2c7662a82b24cf2acb3dbcf0b6",
    "series375.z": "fd39df62dd0e5ce29cdc84e4095b91b50b3d9de6e080d9b1fd7bff655587629c",
    "source360.json": "3455e182068a9998181969298f607c18e2d9b62cbc483370e2982a8408770e2c",
    "source368.json": "7c0911d75a9a9b278ceaab2e510ed5413eb8a2c98504599097e048b1f761e6e5",
    "staged368.json": "d00ec2ec135637167aa7e6d651faa008900a416e06a03d6781d5ac5243b24930",
    "state370.json": "486926f8ed1391f995b984affbfc8dea3d7dd7cc22b846cffbf5d18535b8152b",
    "time368.sh": "c33cbef1eb4c6f11e5d341a06c46a0045d7d84d1eb69d5d44828d61fd1f33747",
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
    "wave361-timed-0.z": "9074952de855d82e2a0218aad0b6f3be031f4e2d25c693d359e83ae98753a2bf",
    "wave361-timed-1.z": "6faca9fe7ad8a0c5d1814b24b38b920f6378e3dbf700de9a70634cec3b2af35e",
    "wave361-timed-2.z": "90715e339ce0dc87629cf0d5072d74a587ee0ccb7afb48b5459862be1df4dcf3",
    "wave361-timed-3.z": "a593ae7f157088fb9559aa0322368b64833262da156b7353adf1ac3cd9d5fce7",
    "wave363-stock-4.z": "8fd3e9b33940cb7d674b17016382eec4f8e350ef689672f386819bf4c4c39d27",
    "wave363-stock-5.z": "06d6fee55a7364f2ce2a5b01bc6b1b748ce0f69bc82225fd8c11cc2910f50810",
    "wave363-stock-6.z": "53ddcfcb4817388fff0fc209386354817a4b6d647bdba993ce7090f2f1fc69c1",
    "wave363-stock-7.z": "59598185b11b15a0de535e73c742e7cf7045b11ee707c705f0cbd59241a5c209",
    "wave363-timed-4.z": "55ae23ea89c0041f1bd6ebb02b0eb9eb9e33c247a0c5f74131368e7b2e50b001",
    "wave363-timed-5.z": "3a808fd2fc8999003045d30484ba93d843da1d0a5522c149a1d5db04fab997fc",
    "wave363-timed-6.z": "50534ac4a3a71413b56e64619575a3a91851466ef537f1e35ead0d438544811f",
    "wave363-timed-7.z": "63fe478f2418e0a0181e3883fa217e81dc35ca03aab0656eaddc32e52417412a",
    "wave369-checked-0.z": "6b190ca0a3f2ab9d7cbade351a8d01c311efaca1533c9cd5e144a09f2c82fcbf",
    "wave369-checked-1.z": "8002088a6e14afe1995e40d180deb6994bf76d7d74ebe2a824ed822156e0f22f",
    "wave369-checked-2.z": "68dfe48f5d15893c3198ad640613d65c08837053e240245ae83cd02b1c05c519",
    "wave369-checked-3.z": "1aacfaba0f7ec1deae5cb30ee7d5296934ed6f423bb2ab88e99b35d7b6468e1e",
    "wave369-checked-4.z": "7018996ffa7b3dcf30b4af6e459f1f8614345c7d96e1b6afffca398bfcff7b86",
    "wave369-checked-5.z": "a608ecbd96358e887e1533072b548adccb0a425f08dc839a0e1ceaeb71528751",
    "wave369-checked-6.z": "af96efb9663c112599baaec04c49649d4e0676748c262b1f2329c781a15a23b7",
    "wave369-checked-7.z": "c86296673ba35de7c2d3ece68a7f9ef046938281053ca7d425b79fbd8693288b",
    "wave369-exact-0.z": "f061f8b284c1c0f68739123b4cb2e4bc5d2ace6c77943d42c463ccf49af39b36",
    "wave369-exact-1.z": "6b49e0b265c696cbb56cea0d55b6c9e576dfd8fa6f9562f2471648d33f035182",
    "wave369-exact-2.z": "9b64c0653e1d9b73c3332a946aba968eafaaded2845e1892c148452e0487ccd8",
    "wave369-exact-3.z": "ab38ebd57b11ffebaf5227bc89ff4f005bce16f1179efb548519defbc14540d4",
    "wave369-exact-4.z": "ada4d1f305709d259420393bd43f568f81d50848c4dd81a06298d26e72f66486",
    "wave369-exact-5.z": "9afa7d4cc46dc67c268d5a030e41737501f2858eb7946510cb7a1162dd210ab3",
    "wave369-exact-6.z": "e4a423c5d996db184ee60bed58c502408202f6b08587bf118ae6518d384882a7",
    "wave369-exact-7.z": "f888c63cadc8eff61756ff52b953c514517b80684617141f65424cf41fca8040",
    "wave369-parent-0.z": "efc2a06a58991d2272212c351c2c92625547177f6e82ff8f68c548b31fd24378",
    "wave369-parent-1.z": "3f6223846cacd81cf611b7765362b5520083a71f94559519cc8735b6b67ded8a",
    "wave369-parent-2.z": "587d82bc62119c2564102592c9bb17648cb33ff3827d0598805f8cad0ac91c28",
    "wave369-parent-3.z": "8205c773d47be3ce6af92367805334ef8416439809c4cc8c6812bfbcaf839cbe",
    "wave369-parent-4.z": "bb84874a7fe5466315eac23a1e306ddf43abb5c18c4fa6a64fba08f0db9efc60",
    "wave369-parent-5.z": "a48e17901105dbac1f5fe4a9670c8ac17c1ac7054f4c8d21a99d55cbaf99ab65",
    "wave369-parent-6.z": "8d1415a6802294b6ec6ed770b15950aeefc74071bb005a2618dfb9fe026bc133",
    "wave369-parent-7.z": "74a8b8513af34edee6505a626f3f38e9b821ff378963bd03b135550fb364e7f0",
    "wave369-stock-0.z": "cf44de6a59552dacc890c31dbc19638c55d351eff061e4728c220317b9341701",
    "wave369-stock-1.z": "fc641dc2b845a90dc7159e8cc56b8b48dc7e3d9ae51d6d3c7806c21d63d7ed5f",
    "wave369-stock-2.z": "88d241f14ca4a1b19aa894cadc5b276d4efb8be838f952479958b82b06cc5694",
    "wave369-stock-3.z": "654570c017fdfd369840cbb8218a36ae8ba251e21903a414e8da7ae5fa5a1387",
    "wave369-stock-4.z": "effff55012d081354cd5978b3edcec4a97a1f83e64460221b695e14cf5fc8397",
    "wave369-stock-5.z": "3cc9e0b7cd88824bfcaff5f4d015c74ec14f4313a635aeb056309f3f7f3683a0",
    "wave369-stock-6.z": "b69bf1e9025393e0b247c2a0f1337192052e9ef7772aec92e464d7fd5b077799",
    "wave369-stock-7.z": "6b99f44b9deacaba5ca315712fd1d6d2bb3b1b9743911e629c181f495b88bf2c",
    "wave369-timed-0.z": "71a01ebe9b7b2b40acb5cd0a800affc2366f2a2e14cfdf2d5e6cfd1ab0ac80ea",
    "wave369-timed-1.z": "dcadbb7fd0c9889ba450c51ed917e0914ab0469d55280a864912631e0f1e2aa6",
    "wave369-timed-2.z": "e352d0f912c69ff63b77aed864cacd44c5560b76282749b2984e24b58ee35a6c",
    "wave369-timed-3.z": "487f5bba3332a6e2dbcd67635c5727723d06767aafce6c733c0adc60659cd39e",
    "wave369-timed-4.z": "25e92b1786a2eadaf49f56df3dd85058c93e1b001faf5f3876d07e8cd02355a3",
    "wave369-timed-5.z": "a06cfff318a21739bcd34281325a84ff5dc84e4ae048678bdc8ad587344ff640",
    "wave369-timed-6.z": "13a0fdd756b982f26eb1f77c466e249d8c30dd8ec316600851877eb5e3edda1b",
    "wave369-timed-7.z": "88047bb0ff12508e2a046604af90fde3f487996b135cfa435582e6e61b794c1d",
    "wave371-checked-10.z": "e0329d5a7abd8da9349e9437eae07605be2cfcc395f819f97e7d82cceed6e657",
    "wave371-checked-11.z": "9650c33a3ed8548f68e4d464b85304255e6203bd1331759b4737528c683df5b0",
    "wave371-checked-12.z": "44ca77ef1e4690747b763bab7e75b4c9b60d4e4d4b3daacd6516a888b97b5656",
    "wave371-checked-13.z": "82240e842241894b7b01463cb0db62c61d651a0d6beece28925b332e32aed9bd",
    "wave371-checked-14.z": "a7077fcda96fa1df0e11849d31d133c7175f7c526d148377effd54eeb1e99e21",
    "wave371-checked-15.z": "cf2acbc4433638f82a9b96fb00c0e5d34a47524bc2dd774e07738b958fefa458",
    "wave371-checked-8.z": "a0ff95f6af9bdadc5296c170f67ffc9176467df1f8a85d651a4270d35e03c47b",
    "wave371-checked-9.z": "a0ba4fca080d441ecca056d4fd487f8cf5ca51ab557ad6d18c1dbdb1cb701c08",
    "wave371-exact-10.z": "563d817f4b1768ac0e98b8817c6f43f9cb3b6e33aab7ec3fb6f59a5e2518ae37",
    "wave371-exact-11.z": "4f6a45734705a372bccccd88763503dba90593690aaebbde983087b0cefc3667",
    "wave371-exact-12.z": "99b1f8db88efb0bae85ea7d2daa005ffc445ba3b6108373f07489f0805e9abcb",
    "wave371-exact-13.z": "26418103586335006d2649793eb560faa213a592f1b12b779393055d8b068423",
    "wave371-exact-14.z": "f559362ee39618383f3bc30e47ae283ea1eeefb8cea0375371e864fb19c6ad39",
    "wave371-exact-15.z": "e25d3a19f93b2ccefbc543e7051834cf6ca40efcdcc9fa7588d719931cf4f5bb",
    "wave371-exact-8.z": "9caa18a8f4d87f854310c19b5efbc771517829247cc7da9a610e2a32827f72dc",
    "wave371-exact-9.z": "4a577ea9cb11f42f6162d008acaa2c8c3d2f6200c4282dd7125c8c2831b58451",
    "wave371-parent-10.z": "bcea0b2eee6596c10a3d8c8860aecbd8f7b76b6bbbdf6b597283697a72306f33",
    "wave371-parent-11.z": "e8ed734dcc03280498179d2d1fc43a3df2c4bbd3e5c2140110a04a3b8d1f5aa3",
    "wave371-parent-12.z": "044153247b1eb985356918bb24b4c3b997c1d60cb67f3ee3e240ec5137e2502c",
    "wave371-parent-13.z": "dfcdc5674ddbbc15dacfcad5edae1a18ff49841781c9e16fca30327e73f60895",
    "wave371-parent-14.z": "dadb11b3c134c0db32a06f67253ad16531a6f298992d77f54e10766a70c10845",
    "wave371-parent-15.z": "b4fe074b35c90ff60f645773f2a364be403a9cb88083283b41b3470ca9cbf10e",
    "wave371-parent-8.z": "10bfc097b610307ebcd7a7db0487e77c0284ab987ce7d8dc6f012e04b1a9c0a7",
    "wave371-parent-9.z": "d7451974fd2facad0bb1f398ebf89252e82317f93fefc182e9cf25adb95a1e71",
    "wave371-stock-10.z": "61856a0501c603baf811f1d09abdeeaa1ad555cc909a1ac4c09cc682833206eb",
    "wave371-stock-11.z": "e324b3a1ff597176978203d3458293adb4cddde7443c516fa3831e222565f834",
    "wave371-stock-12.z": "90ee129ac117150dd6c14cef504a2dc7fc91e4c52214d286d621a087eceb4555",
    "wave371-stock-13.z": "8cbfdec5dee480a7d45f13f7798cde8bf151cde2962768ced071b19e18b40661",
    "wave371-stock-14.z": "a331e0beaf37f973378d6f95d036f27a64f610965011c0949cb2489764e167c1",
    "wave371-stock-15.z": "706fa87de8145d22e096d5fa584c3b43f6ba337ef87a52103903062e3118b485",
    "wave371-stock-8.z": "e5b27aa6c4696a83d668805fd0ea097bec20a68f467cfdfb748fd7be20dd8147",
    "wave371-stock-9.z": "e4d9c13b05d77de886b249776527fba28d12250715ccc663683d1e8aa9d599aa",
    "wave371-timed-10.z": "409a309a6e1feb29140e43e2234c2d15a5a3861fed622db946b3bc6529259051",
    "wave371-timed-11.z": "1e00d57f908c6e6aee0b082e14a1af747c8d06bb834f957490da467f71c929f3",
    "wave371-timed-12.z": "76973af5e3fdd52a281c46094fe6b72db40c0fdae6232afe29192b3d7eb66c91",
    "wave371-timed-13.z": "1039d96f489e9aeb794fe52628718f250d1be2646ee64654882e8339dfb50bf3",
    "wave371-timed-14.z": "c6bd7eccf6e4adfa687552fb881996c91aa52b89380d52e96d56a51319a0ce6e",
    "wave371-timed-15.z": "da4de762ba08b6ab60aad8f76db5629f670b7a24d186b2a71a61a049cfb02637",
    "wave371-timed-8.z": "0079b101be161e635eaf362c00799756629928eab4386d9124e1a01628c68ef2",
    "wave371-timed-9.z": "82ab0f9df576c95d447c2dfc5ba6fe593f81cf28f7593ece3d3092db9b41df6c",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/trial_book.py": "de61a3a078f5478f42fb3e7670a0be5e44d44455a40392b62f4f822b7aa0fecb",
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
    saved = load(raw, "restored367")
    first = load(raw, "plan369")
    second = load(raw, "plan371")
    decision = load(raw, "frozen370")
    need(
        PINS["plan369.json"]
        == "53236967e1c0993a9fe70d484e2a699a3eca5727335a9ff8cbb0dcd8898ded05"
        and PINS["plan371.json"]
        == "973a4c2dbaeed93c9c255cfa2a95ca9220b5dc5f5e000ca0cd73eafd085cf622"
        and PINS["account347.json"] == prior.PINS["account347.json"]
        and first["stamp"]
        < load(raw, "qualified369")["stamp"]
        < decision["stamp"]
        < second["stamp"]
        < unpack(raw["monitor371.z"])["wave371-stock-8"]["start"]["start"]
        < load(raw, "qualified371")["stamp"],
        "invalid prospective trace",
    )
    same(first["frozen"], second["frozen"])
    same(first["rules"], second["rules"])
    need(
        saved["identity"]
        and not saved["launch"]
        and saved["entries"] == 361
        and saved["artifacts"] == 1810
        and saved["lesson"] == PARENT
        and saved["count"] == 142
        and saved["size"] == 85012480,
        "unknown study predecessor",
    )
    for v in (369, 371):
        note = load(raw, f"mutate{v}")
        expected = {f"worker{n}_{j}": 48 for n in range(2) for j in range(24)}
        expected.update(
            missing_call=96,
            duplicate_call=96,
            missing_operand=48,
            foreign_delivery=48,
            damaged_logits=48,
            changed_case=48,
            different_matrix=16,
            reused_prompt=1,
        )
        same(note, {"observed": 2705, "rejected": expected, "adopt": False})


def acquisition(raw, revision, trained=None):
    q, history, values, usage = archive.evidence(
        raw, revision, PINS[f"plan{revision}.json"], True, trained=trained
    )
    same(load(raw, f"receipts{revision}"), {"criteria": q, "resources": usage})
    score, series = study.screen(values, forward=revision == 371)
    same(score, load(raw, f"attest{revision}"))
    same(series, unpack(raw[f"series{revision}.z"]))
    need(
        len(study.response(score)) == 128
        and score["windows"] == 1104
        and not score["adopt"]
        and score["measured_ns"]
        < score["acquisition_ns"]
        < usage["process_wall_ns"] - usage["preflight_ns"],
        "incomplete acquisition",
    )
    return score, history, q["checked"], usage, values, series


def _check_product(raw):
    product = load(raw, "product373")
    same(
        product["preview"], trial_book.evaluate(raw["cpu373.json"], PINS["cpu373.json"])
    )
    partial = trial_book.evaluate(raw["cpu373.json"], PINS["cpu373.json"], count=6)
    partial.pop("journal")
    partial["stored"] = True
    same(product["through_6"], partial)
    same(
        [[v[0], v[1]] for v in product["processes"]],
        [
            [name, int(name in ("stale", "corrupt_copy"))]
            for name in (
                "preview",
                "risk",
                "partial",
                "continue",
                "stale",
                "idempotent",
                "corrupt_copy",
                "restore_and_continue",
            )
        ],
    )
    need(
        product["restored"]
        and product["added_on_retry"] == 0
        and product["partial"] == 7
        and product["complete"] == 17
        and all(type(r[2]) is int and r[2] > 0 for r in product["processes"])
        and not any(product[k] for k in ("deploy", "measured", "g2")),
        "unverified process restart",
    )


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    frozen(raw)
    past, changes = previous.diagnose(raw)
    same(past, load(raw, "attest367"))
    same(changes, unpack(raw["series367.z"]))
    train, history, checked, cost, base, calibration = acquisition(raw, 369)
    hardware, design = archive.identities(raw)
    nomination, state = contest.freeze(train, hardware, design)
    same(nomination, load(raw, "prediction370"))
    same(state, load(raw, "state370"))
    test, _, valid, timed, forward, repeated = acquisition(raw, 371, history)
    need(
        cost["end_ns"] < load(raw, "frozen370")["stamp"]
        and checked["weights"] == valid["weights"]
        and checked["operands"] != valid["operands"],
        "unmatched operands or premature replay",
    )
    result, events = contest.replay(train, test, nomination, state)
    same(result, load(raw, "attest372"))
    same(events, unpack(raw["paths372.z"]))
    data = portable.dataset(raw, {369: base, 371: forward}).dump()
    need(data == raw["cpu373.json"], "different CPU record")
    cross = portable.compare(data, PINS["cpu373.json"], result, events, nomination)
    same(cross, load(raw, "attest373"))
    stamped = load(raw, "observer370b")
    prediction = unpack(raw["risk370b.z"])
    need(
        stamped["forecast"] == PINS["risk370b.z"]
        and stamped["observer"] == PINS["observer370b.py"]
        and stamped["training"] == PINS["attest369.json"]
        and stamped["later"] == PINS["plan371.json"]
        and stamped["original"] == PINS["prediction370.json"]
        and not stamped["safety_vote"]
        and not stamped["adopt"]
        and stamped["fit_ns"] > 0,
        "unbound second forecast",
    )
    ends = unpack(raw["monitor371.z"])
    completed = [
        x["end"]["end"] for x in ends.values() if x["end"]["end"] < stamped["stamp"]
    ]
    need(
        len(completed) == stamped["preflight"] == 8
        and load(raw, "plan371")["stamp"]
        < stamped["start_ns"]
        < stamped["stamp"]
        < load(raw, "qualified371")["stamp"]
        and all(
            stamped["stamp"] < ends[n]["start"]["start"] for n in ends if "-timed-" in n
        ),
        "forecast after acquisition",
    )
    same(
        stamped["frozen"],
        {
            k: v
            for k, v in (
                ("trial_risk.py", OTHER["ironmule/trial_risk.py"]),
                ("dream_vocab_risk.py", OTHER["lab/portable_gpu/dream_vocab_risk.py"]),
                ("test_trial_risk.py", PINS["registered370b.py"]),
                ("intent370b.md", PINS["intent370b.md"]),
            )
        },
    )
    registered = raw["registered370b.py"]
    # The released copy adds the one blank line between dependency groups.
    need(
        registered.count(b"import pytest\nfrom ironmule") == 1
        and sha(
            registered.replace(
                b"import pytest\nfrom ironmule", b"import pytest\n\nfrom ironmule"
            )
        )
        == OTHER["tests/engine/test_trial_risk.py"],
        "different prospective test",
    )
    same(prediction, pressure.freeze(raw, base))
    reliability, orders = pressure.compare(
        Study.restore(data, PINS["cpu373.json"]), prediction
    )
    same(reliability, load(raw, "attest372b"))
    same(orders, unpack(raw["orders372b.z"]))
    observer = load(raw, "product373")["observer"]
    same(observer["observations"], reliability["primary"])
    need(
        observer["forecast_sha256"] == reliability["forecasts"]
        and observer["votes"] == 0
        and not observer["stored"]
        and not observer["activation_allowed"],
        "observer changed state",
    )
    _check_product(raw)
    diagnosis, panels = effects.compare(calibration, repeated)
    same(diagnosis, load(raw, "attest374"))
    same(panels, unpack(raw["series374.z"]))
    study_time, rows = critical.diagnose(raw)
    same(study_time, load(raw, "attest375"))
    same(rows, unpack(raw["series375.z"]))
    return parent, train, test, nomination, result, checked, valid, cost, timed


def diagnose(results):
    parent, train, test, choice, contest_result, check, valid, cost, timed = results

    def observed(score):
        measurements = []
        for k in ("0", "1"):
            shape = score["shapes"][k]
            measurements.append(
                {
                    "region": ("1_7", "8_16")[int(k)],
                    "effects": shape["effects"],
                    "programs": {a: v["all"] for a, v in shape["programs"].items()},
                    "selection": shape["discovery"],
                }
            )
        return measurements

    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "isolated_q6_real_cpu_graph_and_replayed_search",
        "episodes": [
            {
                "observation": PINS["series363.z"],
                "question": "can_idle_removal_rescue_nominations",
                "condition": "fixed_worker_charge",
                "tested": PINS["attest367.json"],
            },
            {
                "observed_target": "q6_output_projection",
                "observation": PINS["prior107plan.json"],
                "hypothesis": "reuse_expanded_bitplanes_and_apply_four_byte_dots",
                "alternative": "form_pair_words_streaming_in_weight_order",
                "intervention": PINS["programs368.json"],
                "code": PINS["source368.json"],
                "ablation": PINS["attest374.json"],
                "switches": PINS["series374.z"],
                "training": PINS["series369.z"],
                "forward": PINS["series371.z"],
                "frozen_candidate": choice["nominated"],
                "observed": observed(test),
                "vetoed_cases": contest_result["vetoed_cases"],
            },
            {
                "hypothesis": "conditioning_on_rejections_improves_next_trial",
                "training": PINS["attest369.json"],
                "forecast": PINS["prediction370.json"],
                "observed": PINS[TRIAL],
                "action_by_action": PINS["paths372.z"],
                "decision": contest_result["decision"],
                "signed_errors": PINS["paths372.z"],
                "crosscheck": PINS["attest373.json"],
                "restart": PINS["product373.json"],
            },
            {
                "hypothesis": "control_order_and_program_predict_relative_position",
                "prediction": PINS["risk370b.z"],
                "comparison": PINS["attest372b.json"],
                "errors": PINS["orders372b.z"],
                "votes": 0,
            },
            {
                "question": "which_work_precedes_each_request",
                "reanalysis": PINS["attest375.json"],
                "paths": PINS["series375.z"],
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
            "mutations": 5410,
            "selection": choice["choice"],
            "search": contest_result["pooled"],
            "forecast": choice["nominated"],
            "eligible_for_research": contest_result["separate_engine_screen"],
            "strategy": contest_result["decision"],
            "portable_replay": PINS["cpu373.json"],
        },
        "avoid": [
            "load_another_devices_state",
            "select_from_holdout",
            "train_on_validation",
            "rank_using_incomplete_calls",
            "attribute_cache_hits_without_counters",
        ],
        "unresolved": list(
            dict.fromkeys(
                [*parent["unresolved"], "q6_service_gain", "queue_critical_path"]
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
