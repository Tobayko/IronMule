"""Rebuild CPU exposure from sealed pairs. Never import eligibility from a profile."""

import json
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_group_record as paired
from . import dream_ledger452_bridge as bridge
from . import dream_ledger453_bundle as bundle
from . import dream_ledger453_mutations as faults
from . import dream_ledger453_proof as proof
from . import dream_ledger453_recount as cross
from . import dream_offline_record as journal
from . import dream_pipeline449_memory as prior
from .dream_match import need

study = bridge.study
reader = bridge.reader
p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "97124ae356560a3330904910fa3b99dc3a22b8ec351e754a7fa4715319cba71f"
NAME = "ledger453"
FROM = "pipeline449"
PREDECESSOR = "lesson449.json"
PRIOR_TRIAL = "attest448.json"
TRIAL = "scored452.json"
MODULES = (
    "ledger453_memory",
    "group_record",
    "recall",
    "ledger450_build",
    "ledger450_faults",
    "ledger450_graph",
    "ledger450_trace",
    "ledger450_verify",
    "ledger450_worker",
    "ledger451_study",
    "ledger451_worker",
    "ledger452_bridge",
    "ledger452_profile",
    "ledger453_bundle",
    "ledger453_mutations",
    "ledger453_proof",
    "ledger453_recount",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "accepted450.json": "7610a79bef773bd9af0b330351c09e4f69bdb99281f700cd54e0b418e08a474a",
    "account422.json": "4f019df3e6c64aa6c452eaebdf5f247e89bc78bef56cc025de43cc32035a96aa",
    "attacks450.json": "37795f0ea21b74fd5825f1b53a55478d20856b8b339d550066351576fe555255",
    "before451.json": "6c752d346b005f0f10b96b06087251d0b78c5fcf36d889c05d2dc8d44024311b",
    "begin450.json": "ff8a3cb8df68e4de5a6728da5ef23a835d339b4a0a1f253ed25e80086552ce16",
    "build425-checked.json": "bff39aa66524acb8f4a8a22c86aeafa1d80ed07b0e18b8c283a2964328b113f5",
    "build425-release.json": "4d8c9c784c23702cb2cb54b54e9374401675a325fc4c7ed4d81f282341f9c28d",
    "build450-checked.json": "bfaf9384011431fac7beca36f12f041e7848c0191632b6afc20fc95d2f6efa6f",
    "build450-checked.monitor": "f0e1a33a40c47388c9a2290995b3a38480ad5e8931fb7265ab1231fb2e79ef5f",
    "build450-checked.stdout": "ef95e9264c0694aad4b494baa44c39466a27eef55b2588704016fdce718fdfa6",
    "build450-release.json": "ac7c3027f2a0798f688c3ab922d1ae3c70081dab160dce91a392a3e2c2fd27f4",
    "build450-release.monitor": "f754a534ee492b433c33b703060aebbac20f38f70c1834de0d690b40f9d3ea46",
    "build450-release.stdout": "3331e7d51ca63f719b173f28f22eb093b12d65856c0960f76a9fa38b3cbbe95f",
    "build450.py": "6ede000beba0ed71149a38dbcd12469cf3b83c771ce7077b55aa7eba5dac6fbb",
    "certify450.py": "8a3ddfc14eb3f5aa8858cb72b060ba16237f619575ac84a4dd749abfa55cf262",
    "choice452.log": "dc5d8b17dd94bd450909f66c64397fbffa071d20448396bea324c63a70aa8e2a",
    "cli452.json": "411d757ef7293c21855a425d965ea3f60fd9640eb853374425e2aa0bc87d16c8",
    "close450.err.relative": "fe5f563a51ef77bd278adf36d23d07344ed3f991afb1ca29bbcfca280a47dac0",
    "command452.log": "1687ecda7e322c6c32839baffb167fcbf09e20f03fdfac7cadf7bae03abec1f3",
    "command452.py": "995ed869be7debdd4626e264e01c7519dd5ce940cd0d73c3959705a7c7e94630",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "complete451.json": "998b0cc20b0af839d32c1bb47b116d350738a8a94b3dc92aa9a52e34a13d26c8",
    "corrupt450.py": "7db3d36152b9ef57cc9604f79d5c58f6e62a694488970ee5c566e0f81eb94e68",
    "corrupt453.log": "7c0a48836587f2c2bfe97e9fb55dd90c5240c7734ca547a2668d88242e0c3a1b",
    "corrupt453.py": "0df56d0a6455435b9a2dfaa91f9bfe046cde65de3a0930dd5c380b46caa6213a",
    "cpu-follow.md": "31a78783d7fb9c5b5e65c0d3ddffc01fb0f9fdf808cd6d9ff64be30b3546f497",
    "crosscheck453.md": "70063e7ef13297c39539b51fc7e9ae4f4ab26fedb8387235ab046d4ffc31b124",
    "crossover451.md": "e0cebcb5e07f39c4fb9d5acd97105ae2fb4ec9671aab63c6b91aa6ea8ae17885",
    "freeze452.json": "c617a2ab345911a9568a01a42d7e3e8ec6a52b3ea7df246025af10e9eb246dc1",
    "gate450.py": "9e4f77ad79cd90c51a93471eac21b317831caf7c66f8c0c3fcdf4f1ab87620f1",
    "gate451.log": "7fa937059ae42c1766763ddabb2bba90273b1947c3b95cc5d350942033fe7f2e",
    "gate451.py": "13c451043dab87cab053ecd10b5ba0031d3f219e47f4d8b0fb159d7bb446a1bc",
    "history--prior425.json": "58bc7f38e1f40bd00ba7935e07e9af70fdbc9ca177a22f55c91ef0575aa43d00",
    "history--qualified426.json": "ef5b7485dd87eda9b7144f1397e7d8ddc9254aed52bccab12f75e2e7f3239169",
    "history--qualified427.json": "45ae13a6de4f7d48f100ccb2138dc2de4d1a77a12c64f013bc20bea19885db9b",
    "history--qualified428.json": "ad2e462424744eaebab1ebe960fbaaddaafa45e526160a3c1bf1f25c69b8781e",
    "history--wave428-stock-0.z": "552797a40b122ad4854e794e33e98a9cc8d261c47460a4a38762090dd1476270",
    "history--wave428-stock-1.z": "4e2924b944cda3cb6d59ccea3d8913b65583dab1febdbb780f33eb9ba758c46e",
    "history--wave428-stock-2.z": "d88cba224aa0a74f0abb34880cbd1591b899f6db25863d62e11034bb8a015c62",
    "history--wave428-stock-3.z": "e3235549be15ff3c6836646bef583dd15733743e8e74a90d0cc0fc2294b88f33",
    "history--wave428-stock-4.z": "0e5f1bda6353d8fcd4cb11e0598451eba17a78ce1916d8965c11cede335aa84b",
    "history--wave428-stock-5.z": "4e3cc4ea732634cd08e1ee81c579e34fea64a5183895e96ac75206ecb30844f3",
    "launch450.err.relative": "1c4b81a3b76d362210ef8a09eced81bd8d639b71b789e0157a64a9d17167a972",
    "launch450.log": "b7f9fc377713e7e9fa31bb0a4b3ae4ba1d7f55d6178e51787ed497c6d3663876",
    "launch450.py": "4e4421ce34cb4777addb519cd5feb362fbec38e537b78225590ced07e149865f",
    "launch451.py": "daf382c43593a4306e20b896690aab019f0b6e3978be7592b8d83b811655e92e",
    "lesson449.json": "1d883af2277b1cbd281dd1139a8c7bfb6ef8303ae42db81d238706e30939df84",
    "limits451.log": "a9ed695631068f616f0bbc711a21dc8a28c35809716f3983baf2c3cee3d92b3c",
    "linked450.json": "d40fadf452a8e2add79e3754bdba930c9ba57112499a226347c53d3e4b781aba",
    "linked451.json": "1462998a3add8babc5fddc3cad528a5e22b56f94c2ca0be4f05131f2f4fbee55",
    "lintaudit453.log": "f8a7fbedcf1ac5d958f5f8cd28f322b535b5c52bee29672cba11efcd09ca017b",
    "lintaudit453.py": "74fe0072b42207fca0da969475f33f15eaaa22846396d09200f7128f010c0aa0",
    "mutate453.json": "689c94be08ff92c698e4979bfb479bad622e98229c7c82cf55da5f9fa5162682",
    "native450.json": "5e25943afbe3fe2e5fac0750c14e7db369928544402f0cb10b4f1fcb65f92a5a",
    "native450.py": "54db92c4d251db741b9402c4e85ecf7afea05351f8b7eb26370afdfd2d5bc07f",
    "next--cli.py": "85f7285e47541436f5bb0a76701de9c07d7a616309c1e14af3c0e7c758d0718a",
    "next--dream_ledger450_faults.py": "7e546ee497dfd889f86015cc6679a92767b929fc3d55714b00f0dcc9f4988a3d",
    "next--dream_ledger450_graph.py": "68f280a4bc7da9bfaa6afaebe20ef05b65e48cbdeef588224bce90064327ddb9",
    "next--dream_ledger450_verify.py": "b18206d8601ebe206792120578ec1308e6909d189e86c18fdf20ab594ba77aac",
    "next--dream_ledger450_worker.py": "179691fac4d00bc212644be7e1c8d89535be3b87d9bf31c3bd0f1f1075db0c94",
    "next--dream_ledger451_study.py": "7bf8f0772d3fc1bf5c7a7feb6c5877203f9889eaa17d478e3c038ec1aaf0ba05",
    "next--dream_ledger451_worker.py": "93f0a1bb2c48086735f0f3572d8c20d4c8e70a9c51b8fce596bd8af0a9f9bf6d",
    "next--dream_ledger452_bridge.py": "287915997ffad32d81ca40149df11fd76e42af89cef858d23f192c44fb412c18",
    "next--dream_ledger452_profile.py": "03b4e12562aef293057385761a03e350deba3d6764e2aa69dfdcd47bc8c67a77",
    "next--native_exposure.py": "69e8aabcaad5a66824231083cab28b37dd65cda85ac4c72d89d31395f867687a",
    "next--native_study.py": "e3acc554eaaea600f8bbc87ead553eb097282c505eb6392f9df8cc3ba8e24c90",
    "orders451.json": "c7d5b2f683ed7c1a8a8d7bc5ef6a311495b2ad639fc356213da59c962f430490",
    "plan450.json": "316593be533d6af0138f53d486bb58a33be7f6d04cc20de3630640ba5dea0ae4",
    "plan451.json": "c353cbe508b1fd01ff0acca96536e675aa33fec2ff50c9abb69744c1e1b9b409",
    "pre451.log": "74844577e71f8f098ef8edbd27163e0e2160ffe626cb22c1cda74434f51b9adc",
    "precheck453.json": "0077c7937e6c20f7584ec3e6549e0ba77374750a544e7d0adc7aa4df72cd2bd6",
    "preflight451.json": "ee2d635493d8963a7aa914fb87d07ba42da96503a23fd297e901dfab2778077a",
    "prepare450.err.relative": "6b2e3e4d6038cd9d04836ef393ba1360ff58a44ae4994a85607f32b8c6569043",
    "prepare450.py": "ba4a1b1cdc6fd9489fe489c2419dd1a2cbe111fc2e6f0bafe9067d44045d6d10",
    "prior450.list": "c3b4b844d973589a1271fd4a5d63ca76072f91bd7b4ac5d5bd714abd281c1f0c",
    "probe450.json": "733791d62153d6407164c8cf93ca8e54863bbebd985620cd5a3fdf98560153f5",
    "product451.log": "ec0be29a1fc84d2917560f326b956022681332a326b59856fecf911604f995d2",
    "profile452.json": "d130db26d335164c67e665c633edc3ec187099c0cb3f20b3019403f709836fc1",
    "proof450-baseline-0.z": "cc0858698a3f9cde922f4565e49145225b20f7ed60beb260416add7a74a4a68f",
    "proof450-checked-0.z": "29f229544e88d9b120cea9533949f8dbb853fffeecbc17be9dc3dc0d2d20aaca",
    "proof450-observer-0.z": "6814199cb1757833a7834d66a53130a991ff09291629da52b48880c32f33a246",
    "proof450-stock-0.z": "4e8ae3916f701d7e3d38d89f9ffe6fa37b11c35acac617198c548a9e2b5a44a3",
    "proof453.json": "0808410b9c698479b1bb7c526ed473a68133c1017028ef1074ee7253af626fe9",
    "protocol450.md": "eaa5a10e8f439d8cdf49e2216236e884b1d596ded8debe5874a63b15788d91ba",
    "qualified451.json": "3315df3c6422640c4bd93cbee78a82600ebfce50275a7e959d2836571ee30a12",
    "record425.py": "920a3d5ca014559ef2f10eeefabb5013943cf1ee3d3151ff06789dd4c77d5f7d",
    "record450.py": "864d112ded49d8182ada09f429012ef4e58fd88de3271dbc89e3172b1c2763d8",
    "record451.py": "621cd3ceeff5441279c4e57d26241877889cd93a1530652f692dcac85913e013",
    "recount453.json": "2347f0dcd1bca8cf1df1732216c916c57f261cc599daf77c6dcde5dec5947d3b",
    "recount453.log": "8c54e306ff42e2e34a6e621e0f515bcd15c948e351393ecc5e67a7e74e8d81a1",
    "recount453.py": "bc68cacccf1387f72aa3a5e79f51fc6df171a37aa23ff263e8227131a4ebb028",
    "recover450.py": "4632390e0245779a090fb2280eff65dae86748a01e1efdcf4167735987f714a3",
    "reduce452.json": "a64d472772d04d7de0793e3043719ab22299cdd3da7adf2b81a7a88d25392783",
    "reduction452.md": "3cdd719d93d555f62439fdea2be22c8e35f6678c6420aecd9e2c61c123f3e508",
    "restore450.py": "0b1f551a4b7fcf96d5f9cf1f6deee1a2c668558ddbeb722e90fe062030bca75a",
    "restored450.json": "39944d638f702232d9831f41c8510c12adf9442a9d5179a6390c30bbb5d03b88",
    "result452.json": "9eaa17e347afe0022aba16ed7591117ce27558ffa07f6a3c68a5f1a6f28806d3",
    "score452.log": "9794027f50eb28026ff58db0dfa6d1c693785098326e9eaecd5f97fd2e66000f",
    "score452.py": "0adbaf769cf75b3512fa98c09f23ffe32fbf6b64445a80d99595b5a89f41a992",
    "scored452.json": "53148dda2c92209c9a49416c4419c4ebed623528d95fa1215ebd70a9b12bc699",
    "source425.json": "2349d49be6e309591a09385598e84d105d5e7e3238e81803961706559f6c0cc8",
    "staged428.json": "825da42e4da93132692c71f8550bfab3725607160c77d49119c727babc95f28b",
    "staged450.json": "ea4fe6a6904d3855d410ca3bbdebcd03ab5285aaea393c38ab0365d1580f433f",
    "supervision453.z": "14b16d7a03f5f1241357354bc00e20af1327950e7037f5fffe58c893435ce6fa",
    "tech450-stock-0-start.json": "92653e5fdd827e932cfad961ec0188653d5bbfce9c27e769b58476f587791201",
    "tech450-stock-0.monitor": "e3010454393a2a6445c8c2d0b6df153bae840ef56d0cd44abdd7dec87089908f",
    "tech450-stock-0.stderr": "3a9b917449ad26b7eeae40afe160da570b174edef00516f847cccbb9a8a9cb06",
    "timed451.log": "9336757a7f87d9fcfd92ef60e10065a53e3979c4edce4f906c567528b101d48e",
    "timed451.py": "c8f780f7e5fffa4e841b5ff8a81cbd50a5d2157a730364a3234c1225bc9100f8",
    "wave451-baseline-0.z": "910570822b28c889aa1cb686baa88bcf7607d4f669116c8c268e52031f9f673a",
    "wave451-baseline-1.z": "cfae6406f13d40a083a85c9528b79adeae481ddb8542bf4f6b9ac2b03f775c36",
    "wave451-baseline-2.z": "09687b16ab4f5a62fb54330c513a4ef2f87aa44ec0434679c1b4d2d0e3d0fffa",
    "wave451-baseline-3.z": "25616e6337668af86132d67c69d926d039aa4a9e7b3092125c1c92c1cf3dd20c",
    "wave451-baseline-4.z": "b83c532c63ef92e9b8285e1f995fa472d681f7b1b4264ad799ee5a28ff4ff2ba",
    "wave451-baseline-5.z": "7bd7a24525bb1d1254d4f794095e0ae6bd12449a0296ad23997fd2ff8778b300",
    "wave451-checked-0.z": "bfad856d9720953cad803dd359be9bcd6dc7882a81024994c52cb99b31a58d75",
    "wave451-checked-1.z": "4a63f421417bca76b1b03317bfab187d573d84cd600c3a6cd015480264b0a80b",
    "wave451-checked-2.z": "34a2ad731cdf96ee3ef6efe2add71d6388fbbb08e15f21a7009896d745eb225b",
    "wave451-checked-3.z": "15b4628a2d2e7b63c2eb0672dc38f8297c16bf8fd840ceb9f086f478ea2e92de",
    "wave451-checked-4.z": "9008063788d4648ca4d6f0af92fc462be7e77e590306df3de921973eb471866c",
    "wave451-checked-5.z": "d45640927985122b539636ad11de7217e068be77e1b638b3e644c4d39042c6cd",
    "wave451-observer-0.z": "23318d03f027c7a4a4cc9aa915a83305a2776de8966986a7b215b20bec0f076b",
    "wave451-observer-1.z": "9237d71c441e2cbc5ea0812ae15ce2cfcd585e665b2ac4a4453ebbc5f7ad70eb",
    "wave451-observer-2.z": "87519cf093b8beb15df159b2d042d24e7009c643075dbc64164041387f503c68",
    "wave451-observer-3.z": "c1a4843b73b9b0a48f01a87501985c8f7dd308c57ec1df5a454f8251bdc8b78f",
    "wave451-observer-4.z": "829344486d8ad7f9d446c213b87d4c4ffe0ff328feb0b948146571d659c74cf8",
    "wave451-observer-5.z": "1eb180e77574598ff5fc2f0f728a6d65f5f576e8348ce9bd3e61eb9e5073a74f",
    "wave451-stock-0.z": "3673e7678d939701cdbbd119e7fa3a853c7059be846573ea25b729583accdbf5",
    "wave451-stock-1.z": "b3a2a7ccc089600db80b4ffd9b5a30a96af0455af25fd21b1b71fc3e195ea26a",
    "wave451-stock-2.z": "c5935c7a6225b549151888ecbe75afc484538c2660091459a953d0a8a4784baa",
    "wave451-stock-3.z": "7fd5d263b8a4b062c97eff168c2bf57c2b8280c3c6f3fa86776e19f971bb7858",
    "wave451-stock-4.z": "84e934469fdaf956df62a86c2c0b812acf94e777805d38383fa4e69b8a614f0c",
    "wave451-stock-5.z": "4dfa96867c1c78d5e0e100021ca86cd2f1c7cc01f904ec0fc41578d13ca7bdeb",
    "wave451-timed-0.z": "551131bdf95ff6e0de5828c206202e1883307a65d66b19c8517b3fbef41e2219",
    "wave451-timed-1.z": "00699c60985e47ed55b8dfd0c8ec9cea9c48a964867aaae6a20904c81bb2a83d",
    "wave451-timed-10.z": "4d5f1c3c4df1125a979959f6b888a64957a610ee2b75cd97f9d7441ad4411d78",
    "wave451-timed-11.z": "16c84750544e39952cd48e3771b00276378a67910eac9283b8083e828fdb4d5e",
    "wave451-timed-2.z": "a9caf1e56e66c6346a48f8138793b02ae3682e0d7b0b49be2e2c1552d790a4b8",
    "wave451-timed-3.z": "ea11b49fee70543ff9929eb55ec1ec536a4c82fada021265692366e0260be9e0",
    "wave451-timed-4.z": "1c65083a6e00c716f305b1ac87b319e9fa7dcd922682fbb5ade4cc8e30347d71",
    "wave451-timed-5.z": "9c0da2a3baa17b6669030b99d9089a8eaea941bd0c1bb90fa1d11f795ac96f1c",
    "wave451-timed-6.z": "0d74dbeef6f23c12039bfafeee06afe6a91428fa6b959d48fdf572c8121e9e97",
    "wave451-timed-7.z": "4c9da47075dcc24424484824054d0a41ff21b15141325198383d26f300fcf63f",
    "wave451-timed-8.z": "01f3dcb39e1ef6ec48a1234ecb611bf17cacdc76c5eab7ad0f744df0bcee1f5e",
    "wave451-timed-9.z": "643467bccb68a6f2f799a81259bc9dec421c2fd78c442a5b42f05beef7a5d866",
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
    "ironmule/native_exposure.py": "69e8aabcaad5a66824231083cab28b37dd65cda85ac4c72d89d31395f867687a",
    "ironmule/native_study.py": "e3acc554eaaea600f8bbc87ead553eb097282c505eb6392f9df8cc3ba8e24c90",
    "ironmule/native_timeline.py": "5f3e743e43ee0a878902fa0eb650008037aae1cc7d5ca1bb71cceb813bbaab52",
    "ironmule/partition_probe.py": "c93bd275d5d59973beca883b583e6a8ac37c174f2b9c7e8ad5333927f57bef05",
    "ironmule/partition_reduction.py": "ab972effa3b394f4f92abe21d4bb9403195598c97bdbf9c0a28a5be9e8e9ce75",
    "ironmule/row_reuse.py": "590e620c12aff47dd38994958d619dc2969af44b2e1a64ddf2b24313992eddcf",
    "ironmule/row_rewrite.py": "5ce57371a8470cb3e9dfd340e31807bce203cfb6012cd7dca1d378b2d28e41c3",
    "ironmule/tile_flow.py": "a859d074873074d08314cfac87bde26415a3b736e90313514da08086af2c9f2c",
    "ironmule/tile_pipeline.py": "db339b721c26d468993d03aa68a7fff30a5b00cbdfb7ef17685a3e67577d7c0a",
    "ironmule/tile_tradeoff.py": "d370bdf73fa82667820b408471dcfe3697963ba9c7ba45b38b76a730bfed727e",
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
    "ironmule/warp_exchange.py": "974801de07ee8ad578dd4f04cc80c835dbb2a11fa6f1f82d10ec3d4949fd7da7",
    "ironmule/window_exposure.py": "592fb2be0b48639751685aabb2ddf749079ae923b154875549c38249cbf30995",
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
    "lab/portable_gpu/dream_equal431_memory.py": "3587cb75ce0d6ade8443f2aa76806265542c2c68303cbfd177e99298a23742ea",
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
    "lab/portable_gpu/dream_ledger450_build.py": "8528a0b7e6d59ad32ae46585ec0943c063828fe04a8eec568ca42dca108d0523",
    "lab/portable_gpu/dream_ledger450_faults.py": "7e546ee497dfd889f86015cc6679a92767b929fc3d55714b00f0dcc9f4988a3d",
    "lab/portable_gpu/dream_ledger450_graph.py": "68f280a4bc7da9bfaa6afaebe20ef05b65e48cbdeef588224bce90064327ddb9",
    "lab/portable_gpu/dream_ledger450_trace.py": "3a24fea4a14aaa1a28ad2a2b9cdb327259f4cee0c1a628f142e16eb3e2bfeceb",
    "lab/portable_gpu/dream_ledger450_verify.py": "b18206d8601ebe206792120578ec1308e6909d189e86c18fdf20ab594ba77aac",
    "lab/portable_gpu/dream_ledger450_worker.py": "179691fac4d00bc212644be7e1c8d89535be3b87d9bf31c3bd0f1f1075db0c94",
    "lab/portable_gpu/dream_ledger451_study.py": "7bf8f0772d3fc1bf5c7a7feb6c5877203f9889eaa17d478e3c038ec1aaf0ba05",
    "lab/portable_gpu/dream_ledger451_worker.py": "93f0a1bb2c48086735f0f3572d8c20d4c8e70a9c51b8fce596bd8af0a9f9bf6d",
    "lab/portable_gpu/dream_ledger452_bridge.py": "287915997ffad32d81ca40149df11fd76e42af89cef858d23f192c44fb412c18",
    "lab/portable_gpu/dream_ledger452_profile.py": "03b4e12562aef293057385761a03e350deba3d6764e2aa69dfdcd47bc8c67a77",
    "lab/portable_gpu/dream_ledger453_bundle.py": "851a67fc8fa9ba504cd001b8f6e903952555fffc09bdf5e57413f8adc0b763d9",
    "lab/portable_gpu/dream_ledger453_mutations.py": "2a8c6ade041745ca9b3b80822fd714ae45183a14f7b8cabe72a3c0475c3053b0",
    "lab/portable_gpu/dream_ledger453_proof.py": "1dcaf4b89bfe5d97d89809bca610bbb0ea9b78e62c578f3868f2c56481073b77",
    "lab/portable_gpu/dream_ledger453_recount.py": "0d3c6b051e297414c4802ff0f337fdbfe9d00d5312032298145bb36a8dac96c0",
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
    "lab/portable_gpu/dream_pipeline440.py": "6ed7f66ea860aaa98274d5224249c3b672807c190b88de80a15070615c025ca0",
    "lab/portable_gpu/dream_pipeline440_build.py": "940145b621b505c775da859119325c907769508811dcc35b4dcf81be850e6a13",
    "lab/portable_gpu/dream_pipeline441.cpp": "561e2bc0139f634cf8c3e25a1c3d20104726c6e8064dc0bb83531ee357218855",
    "lab/portable_gpu/dream_pipeline441.py": "1cd6c4b40cd0590f6d7c426fcba1e5490ccc6194fa566f818bfd75b55ef8f34a",
    "lab/portable_gpu/dream_pipeline442_correction.py": "2520b299b917203449e5bf9d51e743f34e7cdb514f4c821427ecf69d6cec3f86",
    "lab/portable_gpu/dream_pipeline442_receipts.py": "b0e4b4e286ca6c3034bab0216314c6a036118e5a80c8cb970cbfd8cec090d6d6",
    "lab/portable_gpu/dream_pipeline443.py": "f2ff9c769307dfb95d9a9d7978bca283a7337efdb7c9f9f5af00f03a7faf1046",
    "lab/portable_gpu/dream_pipeline444.py": "b93ecf359ca8ca07557fc4f16e5de765545aa0b51c85124f86350d9e9e51edb7",
    "lab/portable_gpu/dream_pipeline444_audit.py": "7f70f6fb27c46f4e7aa34bc09b3fa67cabb588cd45c234be474cab6b1b18722e",
    "lab/portable_gpu/dream_pipeline444_launch.cu": "e18a6c70dacc77f480e58b0869824783e77bfb8d14c399177dc0deb125452d28",
    "lab/portable_gpu/dream_pipeline444_recorder.cpp": "64fd92f1eef7045244a387913758e0b04b2b165344715163fcd709f1b770c13f",
    "lab/portable_gpu/dream_pipeline445.cpp": "fb258dd4ed60e937f1f9cafa6817d78bf537a4610793c30a236e799101e14916",
    "lab/portable_gpu/dream_pipeline445_audit.py": "20956da1459c00269cab30169e67f6a7c735032cd0a00ae293fd47e29dc60717",
    "lab/portable_gpu/dream_pipeline445_ir.py": "c9054c799fee307d2d6a783b9debcbdfb3bb36864a1f40e4577728fedde5eeb0",
    "lab/portable_gpu/dream_pipeline445_results.py": "485a41cf15f1ee0213882468135261384e5b687a57ab79f582dd5c052cf2abcb",
    "lab/portable_gpu/dream_pipeline446.cpp": "b1ab5de60c47ce52113cf57176ff999218c8be7d67ad4dc6de481607bba33fb5",
    "lab/portable_gpu/dream_pipeline446_activity.py": "af964ef7f57db17a51668e82ef674f81df3d3724e5f127282eda198e287136ae",
    "lab/portable_gpu/dream_pipeline446_audit.py": "8afb9c6c6b7b00691c889360d7a311c680198e53e3dfddf2a2435a3230dd6340",
    "lab/portable_gpu/dream_pipeline446_faults.py": "80b3f5f6e2c07fb74437780885de48cff04163f7e7bf50cea521350eaf044aea",
    "lab/portable_gpu/dream_pipeline446_ir.py": "3e6cd9473f51b69d5518beb161ed19236d6144652fe685c5bda1ed811f4d07fb",
    "lab/portable_gpu/dream_pipeline446_repeat.py": "9f42f08f6ce882eb5844ca97290264c2ff3dfc9270f47bdeae374ef4d1a5d8da",
    "lab/portable_gpu/dream_pipeline447_audit.py": "45e432f29555139a7b856d9823be6ad40a7a631d5fdfe5538fb4c890ad59dddf",
    "lab/portable_gpu/dream_pipeline447_finish.py": "087539cfd9d9c4f5478c52507eaeab222ebf774653e4962c2d00f0d980f2be41",
    "lab/portable_gpu/dream_pipeline447_fold.py": "397929cf7fba978593a12509c40a314b73f0682b1da73e9d0ec1188498c6e1b4",
    "lab/portable_gpu/dream_pipeline447_operands.py": "83dfef2f6f3a7a44ed48f0ab9d70d2d1c62c9e8dc3a0b4cbcbfbc56496bde4f9",
    "lab/portable_gpu/dream_pipeline447_probes.py": "081ff631498485883a786f056d12938a1a1938e323a4c30fcc16a983fde84c3d",
    "lab/portable_gpu/dream_pipeline447_stores.py": "0c480f2e8354fd40a6900b607ef8845b3c1e34857c32555bcef5a953b19e88c3",
    "lab/portable_gpu/dream_pipeline448_decision.py": "6da4dece06b1c241acda317705f33805b65c4df920404091eb18d0c831ee6572",
    "lab/portable_gpu/dream_pipeline448_memory.py": "85a976a4d76283f542fec2748d499806468ef807f1ef0b2c0e871658089b8bf3",
    "lab/portable_gpu/dream_pipeline448_probes.py": "6392ac0284c447db22b076ddc4ea25cac857f4d71d49731eb57b3b71a37efacf",
    "lab/portable_gpu/dream_pipeline448_study.py": "285297e69908d28820c2f68e29f8c2414fa8f5a6cd6b5df5b4182faf4bf63d82",
    "lab/portable_gpu/dream_pipeline449_memory.py": "d5ca27e70eb492f735eab0dabc70c58bc909b23a30acfab93803749ab2a2f130",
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
    "lab/portable_gpu/dream_warp432.py": "d2a49386371cd45dc402d33c743a9b1b34018a4d9d36682e87aae32b6483e692",
    "lab/portable_gpu/dream_warp433.py": "06854798abf2ae9a35e6e89008a3849498bc27587f8137a32c1097033ea03ba8",
    "lab/portable_gpu/dream_warp433_build.py": "315dd18dc81210a3fd4e147b27df944a676b77bf05207d84c178309ff162ecdf",
    "lab/portable_gpu/dream_warp434.py": "9167a5418e883c92429b68e6ffd5baf9eb6058e57e9e4d44dd93290b4e985628",
    "lab/portable_gpu/dream_warp435_addresses.py": "02e5a15b679e7bb24bf0302c5807f8a5e9b0b0f6c3f0bdfdaa289476d9b3e3de",
    "lab/portable_gpu/dream_warp435_channels.py": "e48aaa1cf795321dff86c8ae27e67033deb37bbdc8f56389a564f2f9484b0310",
    "lab/portable_gpu/dream_warp435_fold.py": "5d640c4845c2e2d352640d046a1eb84eac9c70a051b8f19d87362f637b02e4d7",
    "lab/portable_gpu/dream_warp435_origins.py": "1572886b5d80da8e754cd4211afadc0a06b17c431bcf6ee06d7367e29b300e4c",
    "lab/portable_gpu/dream_warp435_receipts.py": "fc0de8d2ecf48cf730ac8d6d4b6ef01c427050423cd5235bf2bf51bf894cc7ae",
    "lab/portable_gpu/dream_warp436_audit.py": "b3f676cd0b07053cf7bdc4b53cdc4e08dc1925be3ead3de0c5dc2255c885f46d",
    "lab/portable_gpu/dream_warp436_delivery.py": "fdbeb8b99a6326b06500784f8824586051043358cf1a5399c63104dbed2507a4",
    "lab/portable_gpu/dream_warp436_study.py": "5eca15dcabbb51e91e9c6e5f6e582317d95afdfc16542c77977d6030fbe0e8de",
    "lab/portable_gpu/dream_warp437_faults.py": "c15ddf74415d6604ec07bda3a69508aa69f741606d91f9d285589c2b0bff8fac",
    "lab/portable_gpu/dream_warp437_scope.py": "00cb2278075365dcda285471ac72c1cb1d649e52cb53b42eb838e363e0c57eba",
    "lab/portable_gpu/dream_warp438_decision.py": "acebe5d0b1a261ccb2edabfb983271c978d71a9f4a0afaca9e2281b50258bb10",
    "lab/portable_gpu/dream_warp439_memory.py": "eaabdb7f8f7253149a1c9621a24343d9f89dd3d11e89de3f0994d6223b44c095",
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
    "tests/engine/test_native_exposure.py": "9d2286b998dc9936a11b6b340c43cce5f22587f7bbdae2818314d4c6b97636aa",
    "tests/engine/test_native_study.py": "ab3cc273c68d98e323809c3b641358b586414e1d3eafabfca4863adb6a38a1bb",
    "tests/engine/test_native_timeline.py": "314748bc36eddfd50629adc3634d50d7b5255f025c7166e5f6b8670d0f95341b",
    "tests/engine/test_partition_effects.py": "465275a45c71d051029bfd6f22de8ec3e6f4803c2c1762d0b6342d53675ac99f",
    "tests/engine/test_partition_probe.py": "21757de4c0322f7893a045a9581f5ac54144792464a7dc94aeacee4624b77ea2",
    "tests/engine/test_partition_reduction.py": "e3148bd719b9065aa9b410ccf292c31fa25416bc92aefa98efd016df62184015",
    "tests/engine/test_partition_repair.py": "983a0a8047bb7f9efcc016db76007b6779bb2ac617e6add623d2ceb002b07741",
    "tests/engine/test_pipeline_dispatch.py": "ebb5bf0276ab89140ef07f6d55eb8171ba51cb75a196fdce9857e0e137c8cb3e",
    "tests/engine/test_pipeline_tradeoff.py": "599c0512bf5784000e675d1e7d21a73e2a3321b218ff0b33a269b8bb7612ad52",
    "tests/engine/test_row_reuse.py": "8782d1005b3837f07ca4487ae7d2d233e25774a5f8dc1c6ea9ceec566cb2d11d",
    "tests/engine/test_row_rewrite.py": "f814391c567303bfece929237001ef8f89e3b6bb6e19b00b7e304bbe69c618ae",
    "tests/engine/test_tile_flow.py": "0b411a1aac2f028638a94ba85136320be0611a065259803c0e789ca4f4fa6045",
    "tests/engine/test_tile_pipeline.py": "07f5b226176c866eada1329d26023e7c56611672cd8b97fffb697de8e8924b8f",
    "tests/engine/test_trial_ablation.py": "b7c6bf9f21c35d2c4a56b1450392e6598ad2e96a3a574915ccdb5a8249a458ec",
    "tests/engine/test_trial_book.py": "fa4bf02d792ab80e4372b20c558aa631cf8fd5afa578fdbf2e1ce99ae4aae438",
    "tests/engine/test_trial_coverage.py": "6e9114756a0b0ef8358f9f084fb91315865094760663068fe999887f3aa8f36f",
    "tests/engine/test_trial_curve.py": "374313de281c6ba6708191dd09c73e5b8713872bb96001033aef68e3a4363bb4",
    "tests/engine/test_trial_history.py": "f8e89cf39733a9b4db25fc48f3244b15993c7eb56fb3a0bf26347cbfbeec592d",
    "tests/engine/test_trial_policy.py": "4d16f4470163e6c4e4fb1d2512ea939181a5bd5c6493db2bcf250841722b0c77",
    "tests/engine/test_trial_repeats.py": "e2c283e328d1ca2abbcb9ef0ddd47d3809c217aac47034ccc5b762c0dcbd7c3b",
    "tests/engine/test_trial_risk.py": "c52e91a2952792a2c0d92d89519e89b0ceada800e423d9e9298211baf8b7d16f",
    "tests/engine/test_trial_tree.py": "5792e25456509dc62bed8cb985f0b484555f0d218f422c5126cd6a72fbcd8d27",
    "tests/engine/test_warp_channels.py": "70f4cd30fb319f6a951e2a00d859113260c9f81e89ca785d77b71ca3018497f0",
    "tests/engine/test_warp_delivery.py": "230ce3862ed5f6d08484d54bad0065fbede587e548b67ad1b9c46d6dc3bf6090",
    "tests/engine/test_warp_exchange.py": "68786c34e6e193b22ef66d6cadd236e4e0a22f8cf8704585015b61648d9e2f1b",
    "tests/engine/test_warp_followup.py": "753c80940971699c7c66c7cd03837db226c58dd3d668ad4fc9fea0ead7b88834",
    "tests/engine/test_warp_interventions.py": "f9e4f6c0810438eee4248fb693a23a3f7d9463765a9ccf9ee9b95153347ab96d",
    "tests/engine/test_window_exposure.py": "7350d049cbbfc036b1484f20ffc940ef9cf24b4b9a2432976219e9f82077ea07",
}
load = study.load
same = study.same


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def _commands(raw, stream, result):
    cli = load(raw, "cli452")
    commands = cli["commands"]
    same(
        cli,
        {
            "commands": commands,
            "input": sha(stream),
            "state_created": False,
            "verified": True,
            "script": sha(raw["command452.py"]),
        },
    )
    text = json.dumps(
        {"input_sha256": sha(stream), "stored": False, **result},
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    pin = sha((text + "\n").encode())
    need(
        len(commands) == 2
        and all(
            c["payload"] == pin and study.tech.check.number(c["elapsed_ns"])
            for c in commands
        ),
        "different commands or unexpected state",
    )
    return cli


def _mutations(raw):
    changed = load(raw, "mutate453")
    checks = changed["profile"]
    same(checks, {"deleted": 384, "copied": 384, "inner": 768, "refused": 1536})
    same(changed["module"], sha(Path(faults.__file__).read_bytes()))
    same(changed["bind"], sha(raw["scored452.json"]))
    same(changed["packets"], faults.processes(raw))
    need(study.tech.check.number(changed["elapsed_ns"]), "missing stress results")
    return changed


def _recount(data, samples, result):
    stamp = load(data, "precheck453")
    checked = load(data, "recount453")
    same(
        sha(data["precheck453.json"]),
        "0077c7937e6c20f7584ec3e6549e0ba77374750a544e7d0adc7aa4df72cd2bd6",
    )
    same(sha(data["crosscheck453.md"]), cross.RULE)
    same(checked["protocol"], sha(data["precheck453.json"]))
    same(checked["bind"], sha(data["scored452.json"]))
    same(checked["source"], sha(Path(cross.__file__).read_bytes()))
    same(checked["script"], sha(data["recount453.py"]))
    same(
        [
            stamp[k]
            for k in (
                "runner",
                "module",
                "plan",
                "original",
                "changes_eligibility",
                "holdout_reselection",
            )
        ],
        [
            checked["script"],
            checked["source"],
            cross.RULE,
            sha(data["before451.json"]),
            False,
            False,
        ],
    )
    need(
        load(data, "before451")["stamp"]
        < stamp["stamp"]
        < load(data, "complete451")["stamp"]
        and study.tech.check.number(checked["elapsed_ns"]),
        "late recount freeze",
    )
    same(checked["verified"], cross.audit(samples, result))
    same(checked["rejected"], cross.stress(samples, result))
    return checked


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    same(sha(raw["account422.json"]), prior.PINS["account422.json"])
    account = load(raw, "account422")
    same(
        [account["launch"], account["release_cents"], account["observed_only"]],
        [False, 0, True],
    )
    data = bundle.expand(raw)
    built = proof.replay(data)
    same(built, load(data, "proof453"))
    final = bundle.complete(data)
    pre, resources, samples = study.validate(data, timed=True)
    same(final["logs"], resources)
    same(final["series"], sha(encode(samples)))
    frozen = load(data, "freeze452")["response"]
    report = reader.reduce_all(samples, frozen)
    same(report, load(data, "reduce452"))
    stream = bridge.transfer(data, pre, samples)
    need(data["profile452.json"] == stream, "changed observations")
    result = bridge.compare(stream, frozen, report, samples)
    same(result, load(data, "result452"))
    cli = _commands(data, stream, result)
    integrity = _mutations(data)
    pilot = load(data, "accepted450")["validation"]
    faults_seen = len(load(data, "attacks450")["rejected"])
    need(
        built["control_binary_identical"]
        and built["unscored_stock_capture"] == 1
        and pre["correct"]
        and pre["prompts"] == 70
        and resources["processes"] == 36
        and pilot["counts"]["waves"] == 33
        and faults_seen == 21
        and report["trials"] == 128
        and result["tasks"] == 16
        and result["waves"] == 384
        and result["claim"] == "hypothesis_only"
        and result["measured_speedup"] is None
        and not result["can_launch"]
        and not result["can_promote"]
        and not result["g2"],
        "changed protocol or unsupported performance claim",
    )
    return (
        parent,
        built,
        pilot,
        faults_seen,
        pre,
        resources,
        report,
        result,
        cli,
        integrity,
        _recount(data, samples, result),
    )


def diagnose(results):
    (
        parent,
        built,
        pilot,
        refused,
        pre,
        resources,
        report,
        result,
        cli,
        integrity,
        recount,
    ) = results
    observed = report["total"]
    labels = {
        k: v["family"] if v["supports_isolation"] else None
        for k, v in result["views"].items()
    }
    identity = result["identity"]
    return {
        "identity": sha(encode(INPUTS)),
        "prior": PARENT,
        "trial": PINS[TRIAL],
        "metric_deltas": PINS["reduce452.json"],
        "level": "observed_CPU_cost_with_disjoint_two_worker_wall_time",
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
            "identity": identity,
            "hardware": identity["hardware"],
            "engine": identity["parent"],
            "target": "four_block_Qwen_35B_excerpt_native_prefill_and_one_decode",
            "identity_scope": "two_CPU_workers_ready_tokens_to_second_delivery",
            "built": built,
            "technical": pilot["counts"],
            "preflight": pre["counts"],
            "panel": resources,
            "measured": observed["counts"],
            "engine_partition_ns": observed["engine_ns"],
            "prompt_wall_ns": observed["graph"]["prompt_wall_ns"],
            "decode_wall_ns": observed["graph"]["decode_wall_ns"],
            "prompts": pre["prompts"],
            "cycles": 2,
            "orders": result["orders"],
            "controls": result["controls_per_observation"],
            "timed": result["waves"],
            "triples": report["trials"],
            "perturbation": result["observer_wall_change"],
            "views": result["views"],
            "targets_for_isolated_study": labels,
            "error_feedback": {
                k: x["share_error"] for k, x in report["holdout"].items()
            },
            "delivery_recount": recount["verified"],
            "recount_corruptions_refused": recount["rejected"]["refused"],
            "checked_reader_runs": len(cli["commands"]),
            "native_corruptions_refused": refused,
            "envelope_corruptions_refused": integrity["packets"]["refused"],
            "product_corruptions_refused": integrity["profile"]["refused"],
            "new_gpu_actions": 0,
            "end_to_end_gain": None,
            "ttft": None,
            "cost_check": PINS["account422.json"],
        },
        "episodes": [
            {
                "question": "was_the_measured_binary_changed",
                "evidence": PINS["proof453.json"],
                "intervention": "observer_only",
            },
            {
                "question": "what_remains_outside_prior_intervals",
                "evidence": PINS["freeze452.json"],
                "actor": "discovery_only",
            },
            {
                "question": "does_the_family_recur_on_holdout",
                "evidence": PINS["reduce452.json"],
                "isolate": labels,
            },
            {
                "question": "is_observation_free",
                "evidence": PINS["result452.json"],
                "answer": "keep_both_unobserved_controls",
            },
            {
                "question": "can_partial_measurements_enter_the_ledger",
                "evidence": PINS["mutate453.json"],
                "rejected": integrity["profile"]["refused"],
            },
        ],
        "avoid": [
            "treating_conditional_savings_as_gains",
            "subtracting_peer_wait_twice",
            "reusing_discovery_prompts",
            "drawing_device_conclusions",
            "optimizing_output_checks",
            "scoring_incomplete_controls",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "observer_perturbation",
                    "operator_cost_vs_synchronization",
                    "heldout_code_intervention",
                    "full_service_transfer",
                ]
            )
        ),
        "required": "new_isolated_intervention_on_confirmed_exposure"
        if any(labels.values())
        else "pause",
        "skip": ["replaying_identical_code", "changing_a_service_threshold"],
        "forecast_rejected": False,
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
