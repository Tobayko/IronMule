"""Reconcile both disjoint Q8 screens and separately bound offline learning."""

import sys

from ironmule import trial_ablation
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Study

from . import dream_colpair386_memory as prior
from . import dream_historical as paired
from . import dream_offline_record as journal
from . import dream_ownership_archive as archive
from . import dream_ownership_book as portable
from . import dream_ownership_learn as contest
from . import dream_ownership_study as study
from . import dream_ownership_work as diagnostic
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "a0d93fd99efaa79580db4cb5b8fbd3077d94ceaa4c772163afd437a0554d3d62"
NAME = "ownership396"
FROM = "colpair386"
PREDECESSOR = "lesson386.json"
PRIOR_TRIAL = "attest380.json"
TRIAL = "attest390.json"
MODULES = (
    "ownership396_memory",
    "ownership_archive",
    "ownership_verify",
    "ownership_study",
    "ownership_learn",
    "ownership_book",
    "ownership_work",
    "historical",
    "recall",
    "group_record",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "account384.json": "fe5cc8e868336a747c18b6f55c35cd266a31342d5fe17727ffa4320e97cc0758",
    "attest367.json": "11cc487dc237640673b7c5e12bb7b42297d426d70ec89a358c742759cad66b04",
    "attest375.json": "ec0855161da574c4acba1fe4ef20227f37f24e6a0afea586ec58d6beb66614be",
    "attest381.json": "f532ee702991e822bc46aff6d0d2eb8184cbab03a0ff313d893eb7e34b4b5271",
    "attest385.json": "8dadca2357e8b028bb814f1efe678b422c5db4aaf31eb499ca0a79bd2c4e9113",
    "attest388.json": "49b62a71c1a3ef10be575fcec72c25e394f95604ad567628ca3db2d7e5f4f12f",
    "attest390.json": "e7b075f493a05e91d93df66e9435a8403f434d1db97339cd6997a8456f2a70c1",
    "attest391.json": "51ff7ee691e3d6bde8f477eaf7a077e79908a01f81d93e78f241937997eb7fd9",
    "attest392.json": "d16264e0f43eda24c057b242260b1b023edc13b6b7159eadecd3b0e4cbcbdda7",
    "attest393.json": "18d8d516893575e6a241a39f63761c32990e84742628c39e9aaa3a5e68ddb8ba",
    "attest394.json": "db1308a64a26c76462e7653ab0d9ce722d3f02f4dff987af0e9448eedbb30dab",
    "build387-checked.json": "c6ab58a8fdeb320d4657949839ded4aa6aef2cd3afba50b163f180819376a89c",
    "build387-checked.monitor": "d9be701a5a0ff070ca87724ea061a042e78c29892991c6da8f152577a290d2f2",
    "build387-release.json": "61dda44e4dbb9b5f21b6aee43d5976a01bc9d94a951283f4907f9b55a488beb3",
    "build387-release.monitor": "0fc683e657e7703724039f741bd07d1d0e556386dc8f8080ad3b2749ca872c0d",
    "build387.py": "878559b31bca0563e9d81aebe4cd2562f40f57fb54c4f8ed86cc5c98d16b32da",
    "check387.py": "551ca4e995c741d3f3b8355a4a89de275d05ec95b7d0e5c5056012d34e3c027a",
    "cli393.py": "bef90ab01b073f3918745aa3041d659ff24706957d7f9efee776ef324bbed800",
    "clock392.json": "30d212c2f85a532188961c6c11d58da4f00dd0c50d767bf3480ad3d85c3bd2ed",
    "clock393.json": "d5e16d10fd46ab81bd7510934e3775514bb27a4851cd2b5cb8b453dfd1984fa7",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "cpu382.json": "9c7ed9dee78d1de40f8998112ce9db3df80d2cdda3404b0db07423cf570dc545",
    "cpu392.json": "feef4e4dd2e2c0a89bad3d8600df5ff86bb9cf83c14da3d0590b49f18caf30aa",
    "curve392.py": "d6cb69177cd0d8ce14620e8330a49d427cd931e5adacaf62d2954fc9cd1ace6f",
    "evidence394.py": "b9214cbc5c439a05b6dfeb20e25d8b5b84872809aa2adbbcb1fd69d2cf9f0fab",
    "explain392.z": "22b1073fc5aa08594caf4e8f1e67c3f75c72c530cd63b76c3269a0f644ca9cd0",
    "explain393.z": "15c1e899e91dd812cdcce567066052a6371b1f6f868f88d2c1c2162a0dfc1988",
    "forecast392.json": "a6d3af42681d2541c28f430033279e1a20954308670eb1e16bffc88134c7b407",
    "forecast393.json": "8e9de92a3b8c2f4f87e7cdf1fbb90d76356853cd8241c89dd34af62a140647ec",
    "forecast394.json": "3726bd9e23d29fed41f15b88c9ace208d5d9edea518e73950a6c47bdeb44a33f",
    "frozen389.json": "a9b5f36bf5c5fc730056ee017b93cea8cce4969b60463f5ca84011000eaf58e6",
    "gate387.py": "0cd0d1595109c47cd103b2f64919c5c8d140d31c3bcf3d3382e480ed2da48a7d",
    "history387.json": "90f9d39b94029b089268548c631e1893a20d8ca433965eeb4156f077a78f0437",
    "imports387.patch": "ff99c209ff0efbcf7dd2fb48b01feca24da904b5df09bf7bafb3bf45d9a2a86d",
    "interface393.json": "b14122c1713dde8780729fedb96a63396905dc1ffb0d726af06c35947837eeb2",
    "launch387.py": "06dc1b2da1f1f511a27d85bbb555cdb2151de18b37357acd5c7ff652856ec110",
    "lesson386.json": "9c85f307d9d2f999dfbe1f9eaf36569d4fecd5bd48adbf6a8029d245f254f019",
    "lint393.json": "1a1dba929558decc0a4f7590f780ee401dc0515162b0b9b9ef85a3c3008cd0bf",
    "monitor388.z": "14e0cfcc71e4c3b2494121a69a6498fd2cd307a7f58cc9034156bb4bea79d9b2",
    "monitor390.z": "9a7bcbad96777aafc52b2ed8ba72ebd80a4dc609ca0e14c7d8faa241709b1b18",
    "mutate388.json": "2937a30b097a8a4ad5b9b2e7cb64af2c42fe0039aeec2df0a8e8d7a38749b017",
    "mutate390.json": "2937a30b097a8a4ad5b9b2e7cb64af2c42fe0039aeec2df0a8e8d7a38749b017",
    "paths391.z": "c0b31d8c25ea2298d013b7d7ca4eba17406daf086c15d0dfe6215fd592eafe9c",
    "plan387.py": "9781e87c7c3b3c7be448b7015b3cf4944950fad2d9d1e27ff0dd7768f2d72c82",
    "plan388.json": "bed2a59d245436df1355f8f12a5df009fca90ed8b52b00d4aa08a0842910c84a",
    "plan390.json": "de7832e7d8c7e1c506f56a129c702e5fabf99c0709c5d79bc541649282098848",
    "pre387.md": "d67f92fdbc8610cd4d4176f86b818b10375bfad2c7bb8b67c844e1c53501a85c",
    "pre392.md": "a5c9b855a51ba8dd74503c466176ae5c35e18b038f7e5720f8a34479bfc6a513",
    "pre394.md": "9bdf34da236aafa560d932d46d9e8a3e930ef8f9cd19194edf5af57da5a6c78f",
    "prediction389.json": "ea52603be36840941eea13fab2ac80b9c1b319aac0e1148d96b6bb96db661aab",
    "prev-test_dream_colpair_book.py": "60355dcdecf83229480dfa7fbc3aeb39ba79e2bd094e6d22727d9fd07a2d009e",
    "prev-test_dream_colpair_work.py": "2924b2eec79fb2dc8211232982fe2a3015e5f951241a0ca70639711af56e16e4",
    "prev-test_trial_curve.py": "490c03e60e0d4c80524a3180a70da4f4a0bfc637973daff82acdb3a3d0a7abb4",
    "prior107timed.json": "ddb30b662647220b2f0f7744a7b1f2047db78244f388c5854942aeb4366b028a",
    "programs387.json": "16367f2d64370ade9ecc3633abcafe8104629ce9e6a54e75b5a57d2e244cab09",
    "qualified388.json": "fbc948eacdf8446102b38451b11f3cffba6eadbb0e00cf1716d564537d492037",
    "qualified390.json": "f3e4369ac5cdcca0aa83ea79a6c03f2bdfd6fcdfead355b034e7a0f0a3dc3c17",
    "receipts388.json": "5066fdee16b65b86f87959a4d17c4600d27eec4a9cdef469fbe3bd0eff6a8566",
    "receipts390.json": "28f5ebd167c7eca7a0bf96fcfc7556c400e895618455224382446eb127fb98dd",
    "record387.py": "792649eb002d6825875b133846a5b8b2daa0689d43876e8ade839e6378736c0c",
    "register392.py": "f637c9911e322379d584d8c43b9bb255bf5abe1dd2c3e9075549d543cee71a16",
    "register394.py": "c616ecb929b5e13de718ab244d51bd926c192fee4602cd86ca7b8941e1a4db02",
    "registered394.json": "49e61269a2353ca607245153a9d544e474bf85d56a3c9443a5e2d24b17535075",
    "registration392.json": "9f552096cf93f77408d88d770d1d6949a1dd47a7da10905999cfa5f09daf7351",
    "restored387.json": "1b9754d084b1da89c8d8eee5f1d4660eec19ae8752a985142888b5a41bf26337",
    "retrospective393.json": "cc34631016bb0542d83da1e57c873c160a452e1a6dafc5b92c51627bec0cceb7",
    "score387.py": "ac72259198229447c38ee7ca2ba34d7d1e541bb68164bcef4975817d83837c18",
    "series388.z": "e593956293c4610f07e8dea7ccb6c8556b3cdc27afb1cabfbf91cbd19b748cb9",
    "series390.z": "7117c93bcb0bfae407dc42ff58059b2ab1fd80685f4afab63e3a1f0a377552f5",
    "series394.z": "0de740fb7047e513ef9004230c7d56fae6744e5044cd16aa5949ffb9498cc8e6",
    "source387.json": "4b05d9f585ef292b316b608efde0d1a87d75e1744795a2b071c7efc3c6166b7b",
    "staged387.json": "8ba2c9b7b3eeb3f44707a9ae645c3284f719f5c1e74f5643b64de5776a06add1",
    "state389.json": "989f4aa1d17c32a12eb289bcab22734acb9dab859e2a4d80f2521cd4470c479d",
    "stricter392.json": "61b95fb566bd6d6de0895b8c5171012fe88c3b9cb706aa2b7f0b624dfa5e7ec1",
    "style387.json": "224b809123f576093bee19b665b92570d49e3ffdd2b8750bb8df68fe2b15e03f",
    "time387.sh": "dd4e6892babac4b64ff592701bbf4a15548fd016e227f075c3d17f648ba49ff6",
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
    "wave378-stock-0.z": "c4800252db69c17302a8bd7a74b174c7d6d0bd4b2ca9666201da1e15665c8784",
    "wave378-stock-1.z": "4d17155f67d40686b4f8b999b31f564ee4d2d867abd5c431c99c01d53035eccc",
    "wave378-stock-2.z": "d6d3ed7156bfe032818d90577e577361f3533745528637527178c1b3a3c7bfd8",
    "wave378-stock-3.z": "e20dd81e04fb7b7ab16937c9494bb03a0c1f1104e03227cf62541e7a5a0a607c",
    "wave380-stock-4.z": "b7bdadddb6955fee00abbf3d08ed09d79b1b43e8ae1588b17cadfafd682ecb34",
    "wave380-stock-5.z": "09324da4bbd82ca32fbaaeb8c8aacb692f3d64a168d34c65bdebe47c8332907a",
    "wave380-stock-6.z": "101afee4db5a2710cca4fd0ebe3b65402005ab692cbf17e4f639913ab40bd4b6",
    "wave380-stock-7.z": "245df253e46b4fb3d2dfd66636ea62da53b704632d2ed13074cab3377cd2a38e",
    "wave388-checked-0.z": "4687c33328fe4e60b697bf652320ba100e82e2ef44c407113055851ac58ed6bf",
    "wave388-checked-1.z": "a9efef9493564c56aa6b88f7ff162f381343feb5c32cccdaaad3f55bb7d728cf",
    "wave388-checked-2.z": "5a2e9a31ce0bfd2a54d7049c7685b34ce4aaf529d0efdbd45cb545c620044cf9",
    "wave388-checked-3.z": "fd28908cda5e4934f92f6b631b8e48e676586aabf9a193b252c5d128f225ebdd",
    "wave388-exact-0.z": "62640d18502d66d91adc665de0cde24f8cd0a88404c83e29e059b2747fd22b3b",
    "wave388-exact-1.z": "49bd7b42eed1a5cb35b75a91524197a2c398c14ff24e29f566f3eb0b0d2aef68",
    "wave388-exact-2.z": "291a13344441a7ca0cedc109b7103a63ba755ec461933627aaac5eb140160591",
    "wave388-exact-3.z": "5d9675cdaf21a6ed03eb8c7dad162c2ecd163b8c8f0f73234ae5a8a490af7540",
    "wave388-parent-0.z": "fde67b39b3b9bc3bab26346b8f1e6bd3d1bb21787e9da8c8f60137143d631d41",
    "wave388-parent-1.z": "c0231f18cd69108f1e56feadb1ac0e46d3e4822caee9fa6fc06a8000da9c5aae",
    "wave388-parent-2.z": "590b306fec0bf2b8d33652782f0a34aff1de0c2881410d3b33f17935ac94ddae",
    "wave388-parent-3.z": "911d56ae463485272cc6bd854ef726788b4a49833b05d71a0f1ee8b1c15c2c30",
    "wave388-stock-0.z": "a4ab3d10b6707e927c185b9f597233c0bed0b0d9be6ef4649ce4beec72f3d09f",
    "wave388-stock-1.z": "d9c01ba5751fba01dc1718cf323cf307db3ef1190ea10c93896fa3ccb7ce7b49",
    "wave388-stock-2.z": "b73a5f4f24bae2df6e82101b2817d7f429381f127f71e1fd07653a494cd2664c",
    "wave388-stock-3.z": "bd76cf29a3a75954fce86dbd9a5a686dfacd464d1fca45831ede5e3a859d8089",
    "wave388-timed-0.z": "ac301158465642c99d4b3514694da8f52cf2c971abd42cbbe31ca161af0fbacf",
    "wave388-timed-1.z": "d36d85f1389acef17643c809f333fbbc02f241f8c51baae836bb1b7b35850e66",
    "wave388-timed-2.z": "593f7b6f93f63c4060a9789d30f84688b967372c4e425ec8deeb639530ea6c1c",
    "wave388-timed-3.z": "8e0f332acf6afbecf12088bc12d29a3c97258226021dceebc70a3bc1a73c76cc",
    "wave390-checked-4.z": "bfd393a78b6fe57471b75651caaaec7139316b308a0e7cd17bf7e75e1a75d354",
    "wave390-checked-5.z": "024f51541ab2920fbbc81c5c189ba8217595732e5823ebb29ab9be2dbc685d99",
    "wave390-checked-6.z": "548d2795f1c842a68c0527df14379081224c91cd41c2a5e32ea0e28aa8c770c2",
    "wave390-checked-7.z": "df035dfcf5c9375dec0e42f553b26c966498dddef37b3b02ffd9e78ad5156035",
    "wave390-exact-4.z": "f68f86167618b8047d8afda3778e6164e0d074d8645c718b28e845c41f7c3ba7",
    "wave390-exact-5.z": "c3b69787455ee58ebdfa30eeb026816f23221ba881042b773efdc1a907fd8bf6",
    "wave390-exact-6.z": "db5c3d626f1546d673e73b386b7debd6ed99e0f28c74e49db8c77343224fa2b8",
    "wave390-exact-7.z": "e154dca30f3dcf735fbf04b9fcd06871db78228b547b91dbf91b534146f51a18",
    "wave390-parent-4.z": "504fe8f7cc2fa1b6d488628028123298a32818277962d972528b169eba201021",
    "wave390-parent-5.z": "df8ab299846568cc16755e8963b5c8088072b0ccf9dc78d0a0a3014714b83137",
    "wave390-parent-6.z": "d49971a838e96fc22673c31b4acb93f54f2b221af1538e08274db219d4d6683f",
    "wave390-parent-7.z": "a0cff79a220f50b4ceb7a350f5f91667ad4c841858d65a02e6c6e2d7298df25d",
    "wave390-stock-4.z": "930de61fd1a6ec351faef27aa0b3fa748bb18d14c5977185c06b6070c831be1c",
    "wave390-stock-5.z": "b62eaef4548346008ddb0559c6d1d56d7fd87c71e66e0b7a13165a3cceda175f",
    "wave390-stock-6.z": "5fc8d1cd4d6da73d99e93f252b0d2c305a96a5017afce3f47d9aa63aff7ff091",
    "wave390-stock-7.z": "b9cc788a1530c25f5e143787aef86287feeb07fc9ebe91e4eae8bb1902acb6af",
    "wave390-timed-4.z": "2d276fc1a62e14777c6e96dc43984798a2e47217a2e3dbaf8feb9542ed2c25eb",
    "wave390-timed-5.z": "bcb7bb07337fb542ea039677d29702befa1b7230ef50924d5772cdbbf8df3b98",
    "wave390-timed-6.z": "0633ec98fa232e6c6221e46d296b54431a30784085ece8a8e484f27b935db98e",
    "wave390-timed-7.z": "d78292793727cc7e80984911ca83a03352e5648f8d03086e4174f44e8cb34502",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/trial_ablation.py": "7aaf349d4776b89d6830dd11b1446e74f29de9d84d2fd33fb1e82c24806bacf6",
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
    "lab/portable_gpu/dream_envelope334.py": "9a0b12935ef0fcb1de0e7bd9e29510682e91d9f9aa520385d92fb6b9c65b6262",
    "lab/portable_gpu/dream_expert110_profile.py": "4830bad0292b8e0abfdd3cec161aea7dcb51a3e7d480a3facc3c7ac8c45d365d",
    "lab/portable_gpu/dream_expert110_split.py": "099e0b53807e0788e08f89476498dd0ee92d084b5cfe699d8de82e950eba726c",
    "lab/portable_gpu/dream_expert110_worker.py": "cc44d4c55f9dbf8fcbc3d44c66f234368020e4f070dc16565a40f32b9944982a",
    "lab/portable_gpu/dream_expert111_build.py": "a42a739a56fc6b9bba071651526680e2ea5747ce2e9d5503b53b8b6908f0d6c1",
    "lab/portable_gpu/dream_expert111_codegen.py": "23886a935671faa56eb77e402288c6b85e1292e7ad1fffbc8319c8b1b9e78fdc",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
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
    "lab/portable_gpu/dream_native_cpu.py": "009ef0e9e48626208aafc93d53ca5a24cf526268f8f9898301a2c1915e75a3de",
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
    "tests/engine/test_dream_colpair_book.py": "1327e4e2bc23bc7fc3901e5a2fa705d360562a7af3b3a6e1ea04230fdd2dc990",
    "tests/engine/test_dream_colpair_work.py": "4c53cea32c11918072453f6dc7110caf8369a4ab18f815fed755364e50e9cc2a",
    "tests/engine/test_dream_dense_bound.py": "8401b9e6b369e1a2935e26f276ce17e797fb133ce8d089fda9bfab4c19d81b46",
    "tests/engine/test_dream_dense_live.py": "c41bf49e414034a30f3f98ba529529da2df64c1c4f8f882d93a949b6df341c4d",
    "tests/engine/test_dream_dense_williams.py": "c0128fed098d3f2b2ab28f5075a66c163b4a00ddf165aa03010b9345b272674c",
    "tests/engine/test_dream_historical.py": "1e75726e842f5e62aee9a355aa0da5a491912405e8b914c48960b6f1f9066d4d",
    "tests/engine/test_dream_joint_cpu.py": "d9dcb3a22a0bc0bacfac3cb6cc82b237705d61450833ac234f62bbd0258777ef",
    "tests/engine/test_dream_joint_floor.py": "fdc77f8ab899687ca0ca81cdb454ad8772932c5903c21b126b21be1bcc34a550",
    "tests/engine/test_dream_joint_tail_risk.py": "76ed583fc1105603590f43d651416543197216e255af124ae73fb91948e3f14e",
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
    "tests/engine/test_trial_ablation.py": "b7c6bf9f21c35d2c4a56b1450392e6598ad2e96a3a574915ccdb5a8249a458ec",
    "tests/engine/test_trial_book.py": "fa4bf02d792ab80e4372b20c558aa631cf8fd5afa578fdbf2e1ce99ae4aae438",
    "tests/engine/test_trial_coverage.py": "6e9114756a0b0ef8358f9f084fb91315865094760663068fe999887f3aa8f36f",
    "tests/engine/test_trial_curve.py": "374313de281c6ba6708191dd09c73e5b8713872bb96001033aef68e3a4363bb4",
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
    saved = load(raw, "restored387")
    first = load(raw, "plan388")
    second = load(raw, "plan390")
    decision = load(raw, "frozen389")
    book = load(raw, "registration392")
    work = load(raw, "registered394")
    need(
        PINS["plan388.json"]
        == "bed2a59d245436df1355f8f12a5df009fca90ed8b52b00d4aa08a0842910c84a"
        and PINS["plan390.json"]
        == "de7832e7d8c7e1c506f56a129c702e5fabf99c0709c5d79bc541649282098848"
        and PINS["account347.json"] == prior.PINS["account347.json"]
        and first["stamp"]
        < load(raw, "qualified388")["stamp"]
        < book["stamp"]
        < decision["stamp"]
        < second["stamp"]
        < unpack(raw["monitor390.z"])["wave390-stock-4"]["start"]["start"]
        < work["stamp"]
        < load(raw, "qualified390")["stamp"]
        < unpack(raw["monitor390.z"])["wave390-timed-4"]["start"]["start"],
        "invalid prospective trace",
    )
    same(first["frozen"], second["frozen"])
    same(first["rules"], second["rules"])
    for k in (
        "account347.json",
        "cpu382.json",
        "attest367.json",
        "attest375.json",
        "attest385.json",
    ):
        same(PINS[k], prior.PINS[k])
    need(
        book["spec"] == PINS["pre392.md"]
        and book["file"] == PINS["forecast392.json"]
        and book["program"] == PINS["register392.py"]
        and book["plan"] == PINS["plan388.json"]
        and book["results"] == PINS["attest388.json"]
        and book["elapsed_ns"] > 0
        and not book["adopt"]
        and not book["g2"]
        and all(OTHER[k] == v for k, v in book["pinned"].items())
        and len(book["pinned"]) == 6
        and book["ablations_file"] == PINS["forecast393.json"]
        and book["ablations_ns"] > 0,
        "incomplete learning commitment",
    )
    need(
        PINS["registered394.json"]
        == "49e61269a2353ca607245153a9d544e474bf85d56a3c9443a5e2d24b17535075"
        and work["source"] == OTHER["lab/portable_gpu/dream_ownership_work.py"]
        and work["test"] == OTHER["tests/engine/test_dream_ownership_work.py"]
        and not work["adopt"]
        and not work["g2"]
        and work["forecast"] == PINS["forecast394.json"]
        and work["elapsed_ns"] > 0
        and all(PINS[k] == v for k, v in work["basis"].items()),
        "uncommitted diagnostics",
    )
    need(
        saved["identity"]
        and not saved["launch"]
        and saved["entries"] == 365
        and saved["artifacts"] == 2045
        and saved["lesson"] == PARENT
        and saved["count"] == 184
        and saved["size"] == 91971584,
        "unknown study predecessor",
    )
    for v in (388, 390):
        expected = {f"worker_{j}": 48 for j in range(23)}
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
            {"observed": 1353, "rejected": expected, "adopt": False},
        )


def acquisition(raw, revision, trained=None):
    q, history, values, usage = archive.evidence(
        raw, revision, PINS[f"plan{revision}.json"], True, trained=trained
    )
    same(load(raw, f"receipts{revision}"), {"criteria": q, "resources": usage})
    score, series = study.screen(values, forward=revision == 390)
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


def _history(raw):
    """Prove the two source epochs and the exact three cosmetic differences."""
    note = load(raw, "style387")
    entry = load(raw, "history387")
    same(note["archive"], entry["archive"])
    same(
        note["archive"],
        "d4609c999f6869365f4aa86844b939054607d93f39ecdf29f5f12fb97c12d301",
    )
    need(
        note["ast"]
        and note["checked"] == 17
        and note["patch"]
        == PINS["imports387.patch"]
        == "ff99c209ff0efbcf7dd2fb48b01feca24da904b5df09bf7bafb3bf45d9a2a86d"
        and entry["lesson"] == PARENT
        and entry["active_rejected"]
        and entry["altered_rejected"]
        and entry["unchanged"]
        and not entry["launch"]
        and entry["elapsed_ns"] > 0
        and entry["source"] == OTHER["lab/portable_gpu/dream_historical.py"]
        and entry["items"] == 184,
        "unproved release",
    )
    changed = {k for k, v in prior.OTHER.items() if OTHER[k] != v}
    need(
        len(changed) == 3
        and changed
        == set(note["diff"])
        == {
            "tests/engine/test_dream_colpair_work.py",
            "tests/engine/test_dream_colpair_book.py",
            "tests/engine/test_trial_curve.py",
        },
        "unexpected historical change",
    )
    for path in changed:
        before = raw["prev-" + path.rsplit("/", 1)[1]]
        need(before.count(b"import pytest\nfrom ") == 1, "different import")
        after = before.replace(b"import pytest\nfrom ", b"import pytest\n\nfrom ")
        same([sha(before), sha(after)], note["diff"][path])
        same([prior.OTHER[path], OTHER[path]], note["diff"][path])
    for key in (
        "account347.json",
        "account384.json",
        "attest367.json",
        "attest375.json",
        "cpu382.json",
        "attest381.json",
        "attest385.json",
    ):
        same(PINS[key], prior.PINS[key])
    prior.finance(raw)


def _product(raw, base, forward):
    plan = portable.commit(raw, base)
    registered = load(raw, "registration392")
    same(registered["sha256"], sha(encode(plan)))
    same(plan, load(raw, "forecast392"))
    forecast = portable.registration(raw, base)
    same(registered["ablations"], sha(encode(forecast)))
    same(forecast, load(raw, "forecast393"))
    measured, strict = portable.dataset(raw, {388: base, 390: forward})
    same(strict, load(raw, "stricter392"))
    need(measured.dump() == raw["cpu392.json"], "different CPU record")
    report, paths = portable.compare(measured, plan, registered["sha256"])
    same(report, load(raw, "attest392"))
    same(paths, unpack(raw["explain392.z"]))
    effects, detail = trial_ablation.evaluate(
        measured, forecast, registered["ablations"]
    )
    same(effects, load(raw, "attest393"))
    same(detail, unpack(raw["explain393.z"]))
    need(
        effects["changes"] == 4256
        and effects["responses"] == 256
        and not effects["activation_allowed"]
        and not effects["causal_mechanism_established"]
        and not effects["g2"]
        and effects["measurement_ns"]
        == sum(load(raw, f"attest{x}")["acquisition_ns"] for x in (388, 390)),
        "different interventions",
    )
    earlier = Study.restore(raw["cpu382.json"], PINS["cpu382.json"])
    estimate = trial_ablation.prepare(earlier)
    regression, _ = trial_ablation.evaluate(earlier, estimate, sha(encode(estimate)))
    same(regression, load(raw, "retrospective393"))
    info = load(raw, "interface393")
    lint = load(raw, "lint393")
    need(
        info["replay_ns"] > 0
        and not info["launch"]
        and not info["adopt"]
        and info["source"] == lint["result"]
        and lint["unchanged"]
        and lint["earlier"] == 9
        and lint["source"]
        == "aeb1474887119f4066d1942119fc4d7c2d4c89490d2f4d761390ce647d84f8cf",
        "unexpected product change",
    )
    for key, v, ref in (("recent", 392, effects), ("older", 382, regression)):
        item = info[key]
        steps = item["processes"]
        errors = (
            [
                "wrong_digest",
                "only_favorable_prefix",
                "tip_from_other_study",
                "mode_conflict",
            ]
            if key == "recent"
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
    return report, effects


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    frozen(raw)
    _history(raw)
    train, history, checked, cost, base, calibration = acquisition(raw, 388)
    hardware, design = archive.identities(raw)
    nomination, state = contest.freeze(train, hardware, design)
    same(nomination, load(raw, "prediction389"))
    same(state, load(raw, "state389"))
    test, _, valid, timed, forward, repeated = acquisition(raw, 390, history)
    need(
        cost["end_ns"]
        < load(raw, "registration392")["stamp"]
        < load(raw, "frozen389")["stamp"]
        and checked["weights"] == valid["weights"]
        and checked["operands"] != valid["operands"],
        "unmatched operands or premature replay",
    )
    result, events = contest.replay(train, test, nomination, state)
    same(result, load(raw, "attest391"))
    same(events, unpack(raw["paths391.z"]))
    learning, effects = _product(raw, base, forward)
    overhead, detail = diagnostic.evaluate(raw, load(raw, "forecast394"))
    same(overhead, load(raw, "attest394"))
    same(detail, unpack(raw["series394.z"]))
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
        effects,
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
        effects,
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
                "observation": PINS["attest385.json"],
                "question": "redistribute_complete_rows",
                "condition": PINS["attest381.json"],
                "hypothesis": "two_fixed_chunks_followed_by_atomic_claims",
                "alternative": "use_a_distinct_retention_policy_for_activations",
                "intervention": PINS["programs387.json"],
                "code": PINS["source387.json"],
                "ablation": PINS["attest394.json"],
                "switches": PINS["series394.z"],
                "training": PINS["series388.z"],
                "forward": PINS["series390.z"],
                "frozen_candidate": choice["nominated"],
                "observed": observed(test),
                "vetoed_cases": contest_result["vetoed_cases"],
            },
            {
                "hypothesis": "deleting_one_training_width_protects_next_choice",
                "forecast": PINS["prediction389.json"],
                "observed": PINS["attest391.json"],
                "action_by_action": PINS["paths391.z"],
                "decision": contest_result["decision"],
                "replicate_coverage": contest_result["replicate_coverage"],
            },
            {
                "hypothesis": "more_history_improves_cold_and_half_history_decisions",
                "predictions": PINS["forecast392.json"],
                "observed": PINS["attest392.json"],
                "signed_errors": PINS["explain392.z"],
                "comparison": learning["comparison"],
                "approved_for_replication": learning["history_helped"],
                "previous_outcomes": PINS["cpu382.json"],
            },
            {
                "hypothesis": "matched_program_changes_predict_their_held_out_effect",
                "restart": PINS["interface393.json"],
                "regression": PINS["retrospective393.json"],
                "predictions": PINS["forecast393.json"],
                "effects": PINS["attest393.json"],
                "evidence": PINS["explain393.z"],
                "contrasts": effects["changes"],
                "patterns": {
                    m: v["classification"] for m, v in effects["effects"].items()
                },
            },
            {
                "hypothesis": "predict_pull_effect_by_training_medians",
                "forecast": PINS["forecast394.json"],
                "observed": overhead["forecast"],
                "work": PINS["series394.z"],
                "effect": {
                    "positive": overhead["positive_groups"],
                    "repeated": overhead["repeated_positive"],
                },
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
            "mutations": 2706,
            "selection": choice["choice"],
            "search": contest_result["pooled"],
            "forecast": choice["nominated"],
            "eligible_for_research": contest_result["separate_engine_screen"],
            "strategy": contest_result["decision"],
            "portable_replay": PINS["cpu392.json"],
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
                [
                    *parent["unresolved"],
                    "input_pair_service_gain",
                    "residual_cause",
                    "ownership_tail_and_inference_latency",
                ]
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


def remember(store, folder, *, checkpoint, lesson, release):
    return paired.remember(
        sys.modules[__name__],
        store,
        folder,
        checkpoint=checkpoint,
        lesson=lesson,
        release=release,
    )
