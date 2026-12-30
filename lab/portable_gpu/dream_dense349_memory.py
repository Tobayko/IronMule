"""Restore one CPU intervention and its frozen research model from raw evidence."""

import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_census339_memory as prior
from . import dream_dense_live_study as live
from . import dream_dense_residual as residual
from . import dream_dense_unseen_archive as forward
from . import dream_group_record as paired
from . import dream_offline_record as journal
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "1a558052df12bb13fb2dd931408373200d6c728991a2397666cf940ca2de1fbf"
NAME = "dense349"
FROM = "census339"
PREDECESSOR = "lesson339.json"
PRIOR_TRIAL = "attest338.json"
TRIAL = "attest346.json"
MODULES = (
    "dense349_memory",
    "dense_live_study",
    "dense_residual",
    "dense_unseen_archive",
    "dense_bound",
    "dense_tournament",
    "dense_route",
    "recall",
    "group_record",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "analysis346.json": "d4486630b8796555e3278ad30fa1dec85ed0b23311554ed84cabd608ac8ce948",
    "attest344.json": "9eb63b02caa7169490b6aae035619c3e728a955c02d282917964843d7ca93ac6",
    "attest346.json": "17d886539f12f9af83480080a5cb27ded42a3ae44c015c171e8e9542c01825f8",
    "attest347.json": "d7ff993ebe322ddac8517c5d5c33eb4020343e23cba650354fb55b90d74b4e28",
    "attest348.json": "f23a625f2f82598142481cf4cac05b1806b7fa66fa1f38761e20c79bf010ed35",
    "audit344.py": "cdf3a01ea1c265419c6155c65e77b6ae274155674fcb40c1ef46a4163c0f0688",
    "build340-checked.json": "349c51e2ae5088ae5db8da2182c0a0f645b2bb21e08ac889980d9cb1527af081",
    "build340-checked.monitor": "ba20da4bbc82798aa82aedb9385cd9ebe9a6a93b3169b2b7fe9ef3cd8723c1d1",
    "build340-release.json": "bbc8f1332faefef53f02ed2e152854b5a40ae83b63684087267a7272a1280e23",
    "build340-release.monitor": "d98a613775624d2af2ad566d6454e1973be756a5427582c9f8b6ddf9eb9a4ae4",
    "build340.py": "db25d82eaa33ab644c30a8830b0b7916ff27b543e2ce4d6dd28e243bb03615b1",
    "decision343.json": "0c0432e5b767294dbf58a1b09c64db05c50c6eac6a20b603259f53810a11382b",
    "elapsed342.json": "4b8fe910b32fcd19297c9e58f8e6b2ad491b81c0a47073cc99a892a2a0c0e871",
    "evaluation348.json": "b8e6103e8d7409efb0dc3e7981a8914e1ae7709144f9a76ad897ed26016826dd",
    "freeze341.json": "e451c6ee209eb374268db8df8bc0cc85ef4ab39f92eb3cbbe34c2531a049ab7a",
    "gate340.py": "1b8017718093a88db6c472c76296530d537960af689e35ba308dd474385861d6",
    "gate342.py": "7d9bbeab9ad1d830c1a44188464fbbb948e4eb6a709b81111b78cc3bca6fcc6c",
    "gate345.py": "dc9351be635fc2f934e27f758f3a68c537736a863d85566355f34b7e3dffd6d1",
    "gate348.py": "4a8060074b032cc8d410843209da4d5c0168e39297bfc81d622c8d1c503244c8",
    "hypotheses341.md": "1cef4469f08e183ab96a3f11967b1b5173bbca18e1371d8053a7dcfc026d6d08",
    "invalid340.json": "b584e7ddf8050afbbc70989ff887b15901eb6b5e247cb09f6e87aabe2df732c4",
    "launch340.py": "f5981ed69fc4781b1a46cd8222c066ab24d754c117ac44260583abf61c0b07aa",
    "launch342.py": "741c964250a2d9b1c2341210da73f32416e5ded1e1a3bb0b2dd7b03df3225d7e",
    "launch345.py": "e82412ec2c19db741fdd8f0269e6dda039d05e8944d07d295861359caaa1ae85",
    "launch348.py": "0f6f57be64e8194dc782419813b36952f1b650e2f9c731f197ac8f925940e5a0",
    "learner342.json": "19721bb0d3417562dc888b47f7b814ebf0016c3c1c66ccbc34692a9ad42acaff",
    "lesson339.json": "190470fdd58bc7eeeba415e3ee4e1de70e7b61bb54748adc7485bd501af51b41",
    "model342.json": "4c36dfcfc4d2b2948abd62143c576e9f0952510e666bef5ebfac3aa8c68d2a6f",
    "monitor340.z": "91531680de20d6409af0a3ab89702b0b2e370164419e396652104fb6623acfac",
    "monitor342.z": "0baf75c93fa7da304f4520198beb281c3732718c53e618e84c0429ddb8dc52ed",
    "monitor345.z": "00d616a21c202b615d557121463d45dfef6f4e1f2f9ece7977f05ccfebe52b71",
    "monitor348.z": "c6a9e9037a3c558d33aafbb84e37b1bb452da2ccdfc2d7602aea99d48d779498",
    "mutate342.json": "a4afe324ee9a9e23c762a48a2323fe72d38b067baa1107997e5e30e80e8f6a9f",
    "mutate342.py": "29a9096ddca4ee321afe13157ccbb3ef87515af027f5cc53a7a2de8557020269",
    "mutate346.json": "cb94eb343a2541db4f1fc638fbd9cff4fa4e7499ccf88481f46135437320364d",
    "mutate346.py": "2cae0652368776623b41c0cf7857f28ab737397c7e15f8d9bb5a81c4b16e3964",
    "mutate348.json": "adfba9cbdd68f572a5670e05cb091ef37d6e7aadba9b68f126e345f802645dfd",
    "mutate348.py": "b33997e697e3324d5d6fc64ad7e1c6bbf66ccbc0a39ebc07ff63642a3d934bd8",
    "order342.json": "ae193173b19c82d1a248ccd13deecb082bf07588be8c7e2a283283dba1cbb50e",
    "paths342.json": "0162e3188c59c076ccdf614aac586384b1ee7c2ee2502ca02ef8ef6cff9679b4",
    "paths348.json": "e823f62ef44bd5af5bf38b1ce5ec72a44bbcf1ab6477d6eccb17f89fe3d6a322",
    "plan340.json": "597aff6cb28f69ac98d7197c9df01404651906b4cb6a666785b1322d189103a9",
    "plan340.py": "516d064adf99c8657ff3c31629524ad88749209c9b650a023d78df31267b759d",
    "plan342.json": "bd40a26756e43828b1eb213a0acfcf2a01bc29403d2f20859d58d4d9eb57a6af",
    "plan342.py": "ba1d6186c6fd308c7ddcb76fa1173112a3a23c4d810f62fb916f7ef0a454b2d7",
    "plan345.json": "c2d3094ba0a0855ea231f8a6479cc4267891425038d626431e410a4acd20e40c",
    "plan345.py": "fa63813588a792fafcbfba21eeb3e4bca469e119be3270528737cf552a620cd4",
    "plan348.json": "9ce4b7b68a1f6a995d0a5d8b8a25fe58ab46d37ca30ea2ec09c7fa2657915a52",
    "plan348.py": "af5af3d7252d0eec43f090f1766222ef3175b419a09026efbf20b03976998d19",
    "pre343.md": "604991943d8af80aaaf00f2f5c31b2c7ff32e1d32f36e8d41788d85b5ddadd21",
    "pre344.md": "3d999f762aaee3f47b05de92b9de2e65723a71b88085609bed63aa699a1a18f0",
    "pre345.md": "47c1daaf1be50a1ae46d353f77b2948d0dbb364c25294a267b4158f261e8afdd",
    "pre348.md": "5d9f8330d3d37de1d75438a73af75a16a451d7ae71fee9252e754f7a2d463b1e",
    "prediction348.json": "3c42c7cc6fb66bb7cee76751880db3fa5453bc8c770c55bf939c9603a9996cde",
    "prepare340.py": "67a92ca74f0dff4c3aca89ab8b48d66b541e7b4fa369cf699742528cfb3f59f4",
    "programs340.json": "2403e77058845f718887627137e29739f60c0422d532635c9f19968c3451c84e",
    "qualified340.json": "11113f502873e164c3c68811f216c52e3201144dfb02c8db399209e0c64c7f7a",
    "qualified342.json": "29e881867691ae90bf058af459651812698d3eb25ce715c6b5a0b3fc0f98f748",
    "qualified345.json": "844a3716c0b4e865dd690cd6969e27b3dc589808af5cd1ed785875ddfe00a1ad",
    "qualified348.json": "abbc9b8c63ece86884692867fe4763f9b38e3afe15b7b55272c7be03e6fd8e09",
    "receipts345.json": "7e9ce6df9ababd30e6ad2b6b032964b2ada6cc11f9e5b696602ce1d97ab4323c",
    "record340.py": "74d38a0d9841d9fbd49744cc09fd66de9a4463d837b516744bd277e2a29afd7e",
    "record342.py": "6013678a60045dd9455c895fd00c37629a54276d33f02a0625230f2132af6410",
    "record345.py": "b8956e3f14136fc7943a0c10c067e7b54b0a2dd4c9de2ef7e83ad460cde81dbb",
    "record348.py": "8508a96638a151e0c630c69489caa8fea3f6539b5087e30fef39d87092237777",
    "residual347.py": "076ce885012832ca559bd6e6534722e78dc550547001968020a5cf2b35d7c014",
    "restored340.json": "d0bf72020809c1651877704558d31b28416e303d6886761f70afc24dfd450c36",
    "route343.json": "f7343a857fb5954d8cf97a4da5efa3362fab7663b3cc401da1746ac08c6e7a6a",
    "route343.py": "0fc5c711ead60838b8ee44bbc8447126bb1d1748cdf61c7e451957c4e797554f",
    "score341.py": "474e6a82b232ff3e8f7a106387b838b7983494d3f6b366293901be7736c0763e",
    "score346.py": "d9a0b3bd1cb4609170bf28444304853ae69cac3c2339195069ddbb45b179be30",
    "scores342.json": "5995f7acde8ad318255fc74441c53c32e7ad1532626c84eec51291d5abd28b3e",
    "sensitivity347.json": "d9a96a0bf23922428fe4d21bc078b9a7a3294297b44c58dfad6f8453600e1674",
    "series342.json": "19112ab4633f4b2ddbe8668f3c7b8762e38a12bd602b922eb824106b337be29e",
    "series346.json": "b4a603ee01991d7c7a884547b17bc3e8e3c37a54aafe2b956fd55d390c9b4c4a",
    "series347.json": "1964b8afe3575cc756a01a742ae70c48fd0898acc3316e31a0c77bf9ad1f51ca",
    "series348.json": "e21127bf8086924433c239e183cc6f014ab47e522d3217f0a9abc0cb74203965",
    "source340.json": "a5b8f60114c694efe1aabe11a570d91b14594a2e4cf42b0a37605664284d3949",
    "staged340.json": "3c6e116d094621d89b8574e3975a041c728a082ecf893468ebabd4e37825b64e",
    "state348.json": "cefcf8bf38b278d5e8cdc3ac95f1a6aec7a3817c8e01a18f362300825eff8ccb",
    "time342.sh": "0fcf64639b2bb02e080090437f6836bcb1be7783e25ee179d457ff5f4f7537fd",
    "time345.sh": "aa6e64db8869645461600752ff76bdd468440c568faa4ab11c3fbb12150af16d",
    "time348.sh": "96a33c80132d381f03318771b67c295edbb90c6d32b5046f28210ed4dccbb945",
    "wave340-checked-0.z": "7f803ba8049c8f1015d9ea8695f5e4d1c427a402a0792e52545b65e8a1bc2e7c",
    "wave340-checked-1.z": "0d2d9468190e8fdfcb5bf5648e98334d0e968f087896ba13a55c05a973624651",
    "wave340-exact-0.z": "b39d393ca946fe5d557bb54f17f02be213e7a8143bd94af5e843a681ab454751",
    "wave340-exact-1.z": "1c10673d589e6988f353e299b4a475430a2489f852180800a8ee202763279e4d",
    "wave340-parent-0.z": "1f1ca0a463655ba2c9d7b8af9b2d9b99a0acdb5d33827d48c1ffd714d7f59c95",
    "wave340-parent-1.z": "17c37e0e86a4a33789f77d74b1b4da00f47757d863fb067d1f078ddbcf5939d8",
    "wave340-stock-0.z": "effa9e98e2030d36347ca551f05181d7d6b97fd9e31b707519cb53c6eb851543",
    "wave340-stock-1.z": "8a541b5892f0d313f5ace98e603593fa05faeaaa6c3437762abd9937718ec146",
    "wave340-timed-0.z": "e9d42941e97aaa889a024b7b3830ae1989e576fb895de287d35296a4d5e0ed65",
    "wave340-timed-1.z": "6cb4f87bb6c3bf7e235d727d8af177c6cf9a075ed88d5d120efff41f06665bdb",
    "wave342-checked-0.z": "7f58ddaa5c015cc6a4a7278cdc87e1bb8aadbfad263b3e2153e1317f95a2bfb6",
    "wave342-checked-1.z": "a579f31cadda32b8a243da11b37f70fadef5b9a7a58eaf2a70e78952bec89c22",
    "wave342-exact-0.z": "4465de66b3091a8770b57f5590c05def63d19b20331d352ce540d58dabadf2b2",
    "wave342-exact-1.z": "8717a72bb30214a8f6f70a6f14b8e53d5c4e5bf9fd0ac9525a5dd9b34cb19ad4",
    "wave342-parent-0.z": "bccf43945d8a1ce853ac7bec630cdd499185324f9032ecc75c0d80d679c65528",
    "wave342-parent-1.z": "8bdb2b2121a3437f1116931275b35982344d60fd40337acdb21b83aee92a5cce",
    "wave342-stock-0.z": "502108ba719e9a42c69e6cd83c84fa190633079232f4bfc6df7b4aeff87be69a",
    "wave342-stock-1.z": "862328a690b38d333a6301de68ae1e0ef4ef5e561a5c0c927b2f1e3ad4699f99",
    "wave342-timed-0.z": "0da90b3e2615973ab996002f70cceafdd7d906158f45bf0f8a250dc41f44014c",
    "wave342-timed-1.z": "8cded0f0c57a7e6d99393e44cc3a0f3dfce0bbfe29ca5831a765fdb16af815fc",
    "wave345-checked-0.z": "39ada9d4f8818bf73d714df5499189b4b7c50ca1bca74228427e1678bce6f3b8",
    "wave345-checked-1.z": "867207acc8e5f1b485bbf8c560659c32bbea22f33123fda46e8add301583fb4b",
    "wave345-checked-2.z": "b471686ac79cb892d2d8af8c07d437af063dde8b46100cd440a9cafae886eba7",
    "wave345-checked-3.z": "8d672a0352ad6c369e2ea6c4ec3804d1f9a012d32564865551e2377d10a3dc8f",
    "wave345-checked-4.z": "0dfb2e3276da9a42c55dbb8a6faf4d68adf537913d68930d25b8858080d1f865",
    "wave345-checked-5.z": "40e2dd15b554446cc4baeeccd20b1f0757c7bec8a883b86edde2ab80fd030348",
    "wave345-exact-0.z": "88499ed2ad3e4854a908425679822ce4ee3d7a02f00c1fb868eb089b46b23609",
    "wave345-exact-1.z": "4b7e3cf21ebfe456781f3e8d1943a664fa59a5dbe14acf1e1c9f1155ac555c4f",
    "wave345-exact-2.z": "925f062c172fe06b430b30f9fd1f27ea87414b9b639357e31732257b4886a746",
    "wave345-exact-3.z": "fb15cf2579713528c33d0d8cc7b457d6e41e46f8d03b660165550d248dcab917",
    "wave345-exact-4.z": "a76036d6a06e190160a0021247cdc60271863bb02b991fc9050a8c6dcea2264c",
    "wave345-exact-5.z": "ae3cb800e2cbfee51be69bff2c71fd4a194401d7db04689c67edcf0f38d682c9",
    "wave345-parent-0.z": "43a83b7f9b93a2a471cccc42ea91921814fa34c5dd66455a67310825927ee993",
    "wave345-parent-1.z": "025e1bd3da64de3c4c623c60d27d10d926200af1a212d214091a1ab5fdaba657",
    "wave345-parent-2.z": "834da9a7cfa43981b2f89bc21dac9cb101f97c6d7f5daff4bd158f8ef9d4c69f",
    "wave345-parent-3.z": "c13af9739dc6372380a9b5cf4bc84ad5945324e9184b5d235c912156aab8a9f5",
    "wave345-parent-4.z": "0d3bdc4f005b8cb7ef14485b9348d407366ab7ac022c148dfa10202a27faee08",
    "wave345-parent-5.z": "2aabd3d0b49a107e9a3639b0d2e68dead8e2fdfd26441e45525de910a06c5543",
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
    "wave348-checked-0.z": "9a86b239120364db4fea04ec0de5726ea2af692ab7f8101258992c63a5d5969c",
    "wave348-checked-1.z": "7a75ea9666967a035a47c51a34a17c26a8948bfe3f396f88efe646870a5521af",
    "wave348-checked-2.z": "2e6ddf69468aba5c4dc97067a6e0dde3706a2e1c19ba1ab690d34b04845fac19",
    "wave348-checked-3.z": "3d3ad574c18a49a91c5fe9c7e3f1d4a9e1fef3f5fc3311a6f6c91f0d912001c9",
    "wave348-exact-0.z": "6c5110f7a62c4291563293be1a2c291104e76c47b1d8a3bf7f645205a9a379a7",
    "wave348-exact-1.z": "26164a00f96bcc978c987ad347756eb052b1a9c83ad5d915b09b0cd2900bbf51",
    "wave348-exact-2.z": "2eb823e5300400340f8e9f415f2932c112e9a671f7734a29e67c97a787aa2ac0",
    "wave348-exact-3.z": "6a428e2b12130a1f984d0273d147af6db5f91b5f7d27b0f8869d2454fe08455c",
    "wave348-parent-0.z": "30ecc070a824fc078fe8aa73afe05d0ba095950f60154879ae943e43d026f5ec",
    "wave348-parent-1.z": "63d1e4c325c0d18ff6fb3dd3efa0aadb0bec7698fcf8fd961cadc2849cffeb47",
    "wave348-parent-2.z": "1935b7bcb377e090cbc80a4f4eadd9fcb1ded69d3159fbb79e2c619bcda19172",
    "wave348-parent-3.z": "5d574a999689ce3b3804ce4ae73e92245bfc1e25fd2b32acead1ef5b9021cc16",
    "wave348-stock-0.z": "c7a563b4f78a1fb2f83e925d37a2efbb0766f20aa06e0d36ff7b59e90acea024",
    "wave348-stock-1.z": "c03ee7b88a2ba34b5c6fdbc0ad95ffb16b6de5f0761efd386fff7f9484c679d2",
    "wave348-stock-2.z": "28f086dbc325d6f5f18cee7f917bd1f878aa1e568654ce37d539f69c3213ffe1",
    "wave348-stock-3.z": "f3f6ec3ff8dc6dc13952e7680d9180e39ec068f6482ddeac246285179f5a3342",
    "wave348-timed-0.z": "fb8e965f6e7937c385d587ac944b5b34b985c592ce027059d725b4ab614689b7",
    "wave348-timed-1.z": "9f9a968a3426e13a488725719f58f2b2df9b9883dc9850ba720e7694eeeda2a0",
    "wave348-timed-2.z": "54e466964f69c71a1a7f98bc16a8e7c913baa911dff16fd54bcf5d634c2a46bf",
    "wave348-timed-3.z": "e54830872b2861e36f1dceb9c0ffe903fd1ace517cc45d763b0c8f34466219fa",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "lab/portable_gpu/dream_address329_memory.py": "b1fe11b01f2a254bb1776e4520eb38a27931adae47af3b294af848c1c4617c5d",
    "lab/portable_gpu/dream_ancestors333.py": "5d7393b17a0b9aade5bc27fe133b17deb7a98fa356df68a32512a9b75d54407f",
    "lab/portable_gpu/dream_census336.py": "1d665967cfc755442a4591ae15325b83795710f2d2535540c52f247008c43d43",
    "lab/portable_gpu/dream_census336_worker.py": "c8745c4006b1b4189f48108ee991c95dd9e75d93eff6011186e46d7e4e0613da",
    "lab/portable_gpu/dream_census337.py": "ca09e101fae3270aee6b42a0d31a0777243fe95ca54d73d3da40ab3d1b6d10bf",
    "lab/portable_gpu/dream_census337_archive.py": "06993b040cec5f92da4daa3d5c84581da66abcc8f742b54ed0132d73a92413ff",
    "lab/portable_gpu/dream_census337_check.py": "03401b5e99a4028415b58c6cc8d6d94bc13d547250d0d68b7ef7ecf048816047",
    "lab/portable_gpu/dream_census338.py": "a78cc5a28b389e24fa3809d9bf649e791f08bb527c1515bb2b89233a55f9a980",
    "lab/portable_gpu/dream_census339_memory.py": "125f87f591e5c98cd8003377242d77f17321756162db029b05a1e15f53346c7a",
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
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_census337.py": "950e42a1da869617652ae0e3c7005237ea3c70563811ff13e5488f416d7e4cfe",
    "tests/engine/test_dream_dense_bound.py": "8401b9e6b369e1a2935e26f276ce17e797fb133ce8d089fda9bfab4c19d81b46",
    "tests/engine/test_dream_dense_live.py": "c41bf49e414034a30f3f98ba529529da2df64c1c4f8f882d93a949b6df341c4d",
    "tests/engine/test_dream_dense_williams.py": "c0128fed098d3f2b2ab28f5075a66c163b4a00ddf165aa03010b9345b272674c",
    "tests/engine/test_dream_serving331.py": "9234d91053dc13a456dd8903ef201f4f21d03829f90534bdee4425155f469555",
}
load = forward.load
same = forward.same


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def frozen(raw):
    a = load(raw, "analysis346")
    b = load(raw, "sensitivity347")
    root = Path(__file__).parent
    need(
        PINS["analysis346.json"]
        == "d4486630b8796555e3278ad30fa1dec85ed0b23311554ed84cabd608ac8ce948"
        and PINS["sensitivity347.json"]
        == "d9a96a0bf23922428fe4d21bc078b9a7a3294297b44c58dfad6f8453600e1674"
        and load(raw, "plan345")["stamp"]
        < a["stamp"]
        < load(raw, "plan348")["stamp"]
        < b["stamp"]
        < load(raw, "qualified345")["stamp"]
        and b["code"] == sha(Path(residual.__file__).read_bytes())
        and b["reader"] == PINS["residual347.py"],
        "late criterion",
    )
    for k, digest in a["binding"].items():
        need(
            digest
            == sha((root / k).read_bytes() if k.startswith("dream_") else raw[k]),
            "changed scoring",
        )


def audit(raw):
    proofs = []
    for item, n in (("mutate342", 288), ("mutate346", 684), ("mutate348", 418)):
        note = load(raw, item)
        need(
            note["observed"] == sum(note["rejected"].values()) == n
            and not note["adopt"],
            "failed rejection probe",
        )
        proofs.append(n)
    need(
        PINS["account347.json"]
        == "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
        "different account",
    )
    for x in load(raw, "account347")["sweeps"]:
        a = x["account"]
        need(
            a["closed"] == 48
            and a["pods"]
            == a["pending"]
            == a["current_usd_h"]
            == a["local_pending"]
            == a["safe_cents"]
            == 0
            and not a["launch_authorized"]
            and not a["reservation_active"]
            and x["verified_shutdown"]
            and not x["launch"],
            "active deployment",
        )
    return sum(proofs)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    frozen(raw)
    restored = load(raw, "restored340")
    need(
        restored["identity"]
        and restored["lesson"] == PARENT
        and not restored["launch"]
        and restored["entries"] == 355
        and restored["artifacts"] == 1396
        and restored["count"] == 71
        and parent["report"]["target"] == "dense_2048_8192",
        "unexpected predecessor",
    )
    report, series = live.score(raw)
    same(report, load(raw, "attest346"))
    same(series, load(raw, "series346"))
    counter, rows = residual.estimate(raw, series)
    same(counter, load(raw, "attest347"))
    same(rows, load(raw, "series347"))
    held, table, paths = forward.score(raw)
    same(held, load(raw, "attest348"))
    same(table, load(raw, "series348"))
    same(paths, load(raw, "paths348"))
    return (
        parent,
        load(raw, "invalid340"),
        load(raw, "scores342"),
        load(raw, "attest344"),
        report,
        counter,
        held,
        audit(raw),
    )


def diagnose(results):
    parent, invalid, matrix, calibration, report, counter, held, rejected = results
    stats = report["views"]["all"]["off"]
    selected = str(calibration["program"])
    isolated = matrix["traces"][selected]
    eligibility = held["comparison"]["criteria"]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_cpu_isolated_matrix_and_four_block_cold_greedy",
        "episodes": [
            {
                "design": invalid["preflight"]["protocol"],
                "observation": invalid["verdict"],
                "evidence": PINS["invalid340.json"],
                "intervention": "check_crossover_before_execution",
                "consequence": "exclude_every_timing_before_ranking",
                "labels": 0,
            },
            {
                "design": matrix["protocol"],
                "observed_target": parent["report"]["target"],
                "hypothesis": "signed_vector_reuse_across_output_pairs",
                "intervention": "paired_integer_outputs_with_fp32_lane_identity",
                "ablation": "geometry_layout_sign_and_interactions",
                "evidence": PINS["series342.json"],
                "observed": isolated["overall"],
                "contrast": PINS["scores342.json"],
                "ranking": PINS["route343.json"],
            },
            {
                "design": report["protocol"],
                "hypothesis": "dense_share_scales_at_inference",
                "intervention": "arm_" + selected + "_during_cold_prefill",
                "ablation": "disabled_and_observed_original_arithmetic",
                "expected_55": report["primary_55_expected"],
                "actual_55": report["primary_55_actual"],
                "error": report["error"],
                "failures": stats["misses"],
                "actual_by_slot_and_order": PINS["series346.json"],
                "sensitivity_only": PINS["series347.json"],
                "evidence": PINS["attest346.json"],
            },
            {
                "design": held["protocol"],
                "hypothesis": "history_improves_safe_acquisition",
                "intervention": "nonnegative_log_gap_between_median_and_worst_saving",
                "ablation": "no_prior_original_and_simple_baselines",
                "training": PINS["scores342.json"],
                "state": PINS["state348.json"],
                "forecasts": PINS["prediction348.json"],
                "observations": PINS["series348.json"],
                "decisions": PINS["paths348.json"],
                "comparison": PINS["attest348.json"],
                "verdict": eligibility["decision"],
                "no_training_on_holdout": True,
            },
        ],
        "report": {
            "target": parent["report"]["target"],
            "binaries": live.live.matrix.BINARY,
            "identity": live.live.check.identity("stock"),
            "orders": 2,
            "controls": 2,
            "program": calibration["program"],
            "checked": report["preflight"]["checked"],
            "resource": {
                k: x
                for k, x in (
                    ("invalid", invalid["resources"]),
                    ("isolated", matrix["resource"]),
                    ("cold", report["resource"]),
                    ("forward", held["resource"]),
                )
            },
            "mutations": rejected,
            "counterfactual_only": counter["views"]["all"]["off"],
            "all": stats,
            "passed_cold_criteria": report["passes_four_blocks"],
            "calibration": calibration["history"],
            "forward": held["comparison"]["methods"],
            "retained": eligibility,
        },
        "skip": [
            *parent["skip"],
            "training_from_v340",
            "claim_service_from_matrix_times",
            "refit_on_forward_holdout",
        ],
        "unresolved": [
            *parent["unresolved"],
            "full_35b_context",
            "independent_hardware",
            "gpu_transfer",
        ],
        "forecast_rejected": not report["passes_four_blocks"],
        "training_labels": calibration["labels"],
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
