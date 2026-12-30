"""Bind a rejected locality hypothesis and the independent journal timings."""

import json
import sys

from ironmule._experience_store import encode, sha

from . import dream_address328 as replay
from . import dream_driver322_memory as prior
from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_readset324 as reads
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "16e38aa7032c0a9899d24b0aa7434feb914d3fd5a7a26410b1bd579c2699b6f9"
NAME = "address329"
FROM = "driver322"
PREDECESSOR = "lesson322.json"
PRIOR_TRIAL = "attest321.json"
TRIAL = "attest328.json"
MODULES = (
    "address329_memory",
    "group_record",
    "recall",
    "readset324",
    "reuse326",
    "reuse327",
    "address328",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "pre323.md": "d21e151feb98a6925d881063a74c3689dacf8ea6f8470a0a6af8d9f8699cc966",
    "measure323.py": "692e7890eb2ac7280ee1b8a97619018dd1d059b06569f6989e76764be7572ff8",
    "study323.json": "1f8e7bd518a1a468d698a3e51241557ec3ecdf48207b20311b52cf14c00104e6",
    "pre324.md": "b6edfd6e1c01d4e46ee6c459f5bba1f333d21472d8fb41182e1f0d627b8def0c",
    "measure324.py": "6e76dd421a52b9cd84d7fcd399c3985d6c9ca09dbee1b50e6676c0ef27aff7f5",
    "study324.json": "923353a01b192b1a0bec21be0999468e93476ffe4ffe8340e000bf49f5d7f44a",
    "evaluate324.py": "10ec0331aa9359da72978e5315691a9130958e75033955870b70358b76605439",
    "rollup324.json": "5a4ecbfc8679e46fdcc4b0a3ba5dade4eade237f5d77cc9c65107dc1461bfe57",
    "recall325.py": "69fbed21e15fcbb758b577e10ca9ecb8a0e4166a6968d0e2038788f35bda7cc3",
    "restart325.json": "b07d0563aa2d1c32cad9dbe04d77c7629d4909c8571677c922e476821446af18",
    "recall325.json": "fe70b552d461f06d0c51385738d9437e21ff98d92b4156c587ef4b6e20a34da5",
    "input326.py": "7e241b4580e6e181c201067cb76e131807251ebc42ca2e839b55f4b878b374b3",
    "input326.json": "d02dc47ec2d3b0bcd85bac0229980f2b97ad3670d4e00192494691e6d44fa383",
    "pre326.md": "ddca24cab91ef8103c3fb34515fbf718aa481e09f24b7c47f208b9d89e6ade37",
    "terms326.md": "64e1977afea785d91bfa8f3c717ff01a2e48f53ec515404fc4226575d7f5c260",
    "plan326.json": "aad6bc57f8eceffe91d5788d282c115313ff3ee06c132ad019f4f6eb5ea8176e",
    "assessment.json": "73282bd6d9e727227597faeaff5949505dba748c67afaba1e73da29354855df6",
    "packet.json": "336e8432b2c7b66bcb95bc56eb9820762fc80db314b29a564a788702e59e6f92",
    "plan308.json": "558e62a0b7e243b76ab426eef9e3b21aaf151f6a7b88c36456bec41f7fb8a96d",
    "reference309.json": "271bfb95ea802922ad67cd1cf8a9a90e3653db08b4960f8d32a96619b9939596",
    "freeze326.py": "430747ec9655f239ab62e5751bb0db25d8bddd36d448662989f506bd91d7fae2",
    "run327.py": "e8462ffbbd393b8f24131600162a53e9e7c0a6dc6d1ccedf08bbdaaefd577f3a",
    "score327.py": "c1105655065d1151260611fecae145bc2a1ca89b4cd164cbf950b8bc513902ca",
    "assembly326native.z": "2c6098432a540bf6243444b26d31ad069a7c4a9baf0f445c85e09ff2e2ad6462",
    "assembly326check.z": "d6bf49be046bbfd9eca025e82b2f936d2b6c3fed56cf10acb2038a80f0e0cfd9",
    "sessions327.json": "b7daeb13173b65d271a0451314c602ae0eed077579beaebac6a6b8b82589d38d",
    "monitors327.json": "9e86f690995cb4a0bfe15373669249b58795e7af2028955d0b7c6aea36b5f226",
    "address327.json": "51409b8b72b9aff185591eefcc5e3a20363558513930c89f236f33589328c725",
    "cases327.json": "08edfa09723f960bdd81f05314139b7dc85e7ecb8c826b7e11c9db51a434b0c7",
    "mutate327.py": "f3c1722e64a74b1f0d010308532c2998739abdf333774d13abf53212c6617bc6",
    "mutations327.json": "34e660a00d3202f3901f653a4b37ebecf6a809668e601bb1cc801d61318c5a3d",
    "lesson322.json": "9027215b8c161c6320cc5af7b58f9229c6a10a390eb48dcc3f75e93f62f6d75b",
    "account327.json": "8ef61fa94ebbd8c4a36a96703aaf12e24d0e571f49b32715305350ac2c90d906",
    "q327r0s0.z": "f33bd4021adc1f12e005323c0bf534adbe20a70dc7e24c3310feb5198bc68708",
    "q327r0s1.z": "f9f335d2057c7910091189a7e82183b7ab450e7160a8ca1140aacffdcb40b1e3",
    "q327r0s2.z": "26b2862add47ac7bd709675728f391ecd038167a6eb9ef27aa8f33179fcb23e7",
    "q327r0s3.z": "d737d7b040b91de85f5ac43c9863704585ef0a923c6ad6a03344b9594467e0c0",
    "q327r1s0.z": "fa9ac10af65725d3e1b648cac136d7523db0ffcded91599a8b629cbd4a8da4c5",
    "q327r1s1.z": "71dd525b73db0937eea2f655f727191b8b924aeb602aebae9d5318ab633f2791",
    "q327r1s2.z": "231be5e4b25b15456e851766a4fb44c3e5920ad531f37d060ab99010b254d900",
    "q327r1s3.z": "6ded635bf0f4cfdd8dd4faf45927244116242c869a5f4aeedc5994c3bb50c13b",
    "q327r2s0.z": "a48b2b33cd2cf011382ec284d99983c43145e938c45e14663e36032a09190ac4",
    "q327r2s1.z": "a3417ec6f3eb68c55a46bf0c00c26fcdf8e79d8edfc26d479522583b054ff900",
    "q327r2s2.z": "374ce73b33149bbecae9783ed137c89c15310299869dc045ed0805d1787519b9",
    "q327r2s3.z": "7c78af5bafe2c18b11e2d89441b406c39bfa0341cd1c69027d1813a7907f456e",
    "q327r3s0.z": "f731d1d7c942dc0b8b34fa314579c31c6b3b13fb35bc9f1abc529e37dfa6df43",
    "q327r3s1.z": "c9318c2492e8bf005c11f53925bd75fef93be7c9b1caaae24cfd986023889050",
    "q327r3s2.z": "1d23233deb6aed2ad3d4158c593f721256a164692e4d42edbe6224bcca6550fb",
    "q327r3s3.z": "8d8cab520f1caa7578b6076e70dae8b441fbdc7be22fd44ec1295e69f49fbedf",
    "q327r4s0.z": "6d1fe3076b78b053c25117ade9eb8dd6a864ddf26a0b703a9b897e30502a553f",
    "q327r4s1.z": "800ebe52acf97b9b032444b6e73b21912627be7114e0327d119d674fd8aec650",
    "q327r4s2.z": "6153a43b4eb9d32b6ddb4922e78719b04fed4f2385e77b9b04cb6b6ce73f8e49",
    "q327r4s3.z": "a35368d70bbb93d7df1c37b3900016f823b173f75ce24caac903c213cafedbf4",
    "q327r5s0.z": "12eec016fb32b718ddec469f9d3ca0c133e0246223f24fdde6c883a887f4ad10",
    "q327r5s1.z": "f07b69480de23250a2004b6da399f1418e17a42892fdd27f71c05a41c3cb873f",
    "q327r5s2.z": "53981fa90bf73b3bf7395dd595812f58f4bd064fb1d18145bfa8e929cb3afaaf",
    "q327r5s3.z": "1ade150497ea09fc91c2a04f8c65f7a0f266fbeaf32bca4433f63001a9639e69",
    "q327r6s0.z": "ce767ae7488c9769b443529b07365f3e7ad371447beac0c4133f480f54f0e256",
    "q327r6s1.z": "8a0c46160e2ae2b0aa1740b750c93931f1530913c157ca0862a3f901f149e1a9",
    "q327r6s2.z": "46ad9f543e82371fdf321044070f6f50ab41cd138f4d62546cf646e1ac109135",
    "q327r6s3.z": "13183fcf82cc0aaa71c6a9c3b5bef1163fcfa9266ac68ec61fa39fc8cfaf36fc",
    "q327r7s0.z": "c39b04c343291eea3614aa87f467668d0e7fc59b1a52058138f8722a90c2ef2a",
    "q327r7s1.z": "2565e0db266787ee12da9d4efd6bb760e7bcca8a97451e9bc52fba6f6085bc68",
    "q327r7s2.z": "c5053bee019aa173c0934a386ff167b8e94fede3f8cc2f6d689ff63b58d7f465",
    "q327r7s3.z": "9631bf2cedd7a895d60dac1f2f6087cd73e54507ed6da4df33b821b740119408",
    "q327r8s0.z": "005985371efda1adb66dc790e779f12002bf9f3fec2f6e33aded993357710106",
    "q327r8s1.z": "538e038cf54c670cad09b4dc189f0a5e10680df4f974f59c802ff53c0f11a9c6",
    "q327r8s2.z": "4321d21b4b2d9142dd2a6490c622c4f2d4703858a50273d98403c471543928a1",
    "q327r8s3.z": "2eeb6f866f6f23a696afb964309389ae4bba33a278f49119a5274643392a70f1",
    "pre328.md": "344b6d2e386c7e2a20054c734b0e8e1dea4b030c7f6fef4809fb67eb1f37e92b",
    "contrast328.json": "78e6ca7c8094a54c3cb703b30490478dc33cd2380f4050bd6b3635c63faf1f64",
    "crash328.json": "e3e08f9f156ae211829b211342613c8f0ea9860116c82011d7b71652dd992c82",
    "crash328a.py": "0ae057a6f69261db5c8e3f7f6a9729601d3a7fdd8d98194ac41bfac4274dd3d9",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "attest328.json": "f1647c5e1c0369a0afe12a16402a6295c72b9ba7c82bcabaca8fe6327354dee5",
}
OTHER = prior.OTHER | {
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "lab/portable_gpu/dream_address328.py": "0597f921ff86465dd29bde9f4f46ef1f034902880810822d51beacdf604661ed",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
    "lab/portable_gpu/dream_readset324.py": "c7b459bbcfd6c9def7760834ca910b7bdc33a22dd9a39e2ddcf24ef23511fa37",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
    "lab/portable_gpu/dream_reuse326.cpp": "c438231fc36a77d865902491741c4cc3b83044a3632053f6097b5a1813de4832",
    "lab/portable_gpu/dream_reuse326.py": "3da4708d93c877e33534dc80264cb659c3eaa2ce0294f929087ff7ebefd19c19",
    "lab/portable_gpu/dream_reuse327.py": "5f30805ee8fee5ffdf56d209dae7e1a2714402eec63c5b967407e30823f97632",
    "tests/engine/test_dream_recall.py": "4dd43874dbd973be0ce1969c1b1137c9073cdf3a659bd7aa4b5d740dcff9c739",
    "tests/engine/test_dream_reuse326.py": "c3e97b4f87a7dcf12a07f38e91822f7a6a131b98a12ff0ab785702e3bde19275",
    "tests/engine/test_experience_groups.py": "855bce753a00af22676a72b0122298e0e6cd8843b3114102ac07748b3b2bbd66",
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "lab/portable_gpu/dream_driver322_memory.py": "4431bed565c6b2567208eee943e80374fdd07b50a8fd6f344ff0871875c4fe3c",
}


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)

    def get(label):
        return json.loads(raw[label + ".json"])

    check = get("study324")
    need(
        check["code"]
        == {
            "measure324.py": sha(raw["measure324.py"]),
            "pre324.md": sha(raw["pre324.md"]),
            "experience.py": OTHER["ironmule/experience.py"],
            "_experience_store.py": OTHER["ironmule/_experience_store.py"],
        }
        and get("study323")["procedure"] == sha(raw["measure323.py"])
        and get("study323")["plan"] == sha(raw["pre323.md"]),
        "wrong readset implementation",
    )
    verified = reads.score(check, get("study323"))
    study, post = replay.audit(raw)
    need(
        encode(verified) == encode(get("rollup324"))
        and encode(post) == encode(get("contrast328"))
        and len(set(get("mutations327"))) == len(get("mutations327")) == 88,
        "different prior or follow-up",
    )
    interruption = get("crash328")
    need(
        interruption["sha256"] == check["database_sha256"]
        and interruption["rolled_back"] is True
        and (interruption["crash"], interruption["error"]) == (72, 776)
        and get("recall325")["lesson"] == PARENT
        and get("recall325")["same_bytes"] is True
        and get("recall325")["labels"] == 0,
        "changed recovery",
    )
    report = {
        "group_reads": verified,
        "intervention": study,
        "diagnostic": sha(raw["contrast328.json"]),
        "restart": interruption,
        "mutations": 88,
        "workers": 42,
        "cpu_only": True,
        "cost_usd": 0,
        "service": False,
        "gpu": False,
        "adopt": False,
        "g2": False,
    }
    need(encode(report) + b"\n" == raw[TRIAL], "unexpected effect")
    # Use the verified JSON representation so an in-process replay and a
    # reopened journal agree on arrays, including the recorded trial orders.
    return parent, get("attest328")


def diagnose(results):
    parent, report = results
    trial = report["intervention"]
    need(
        not trial["supports_locality_intervention"]
        and report["group_reads"]["use_for_group_recall"]
        and trial["count"] == 12288
        and trial["outputs_per_arm"] == 18391040,
        "diagnosis does not match the observed experiment",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_cpu_arithmetic_and_local_journal_only",
        "episodes": [
            {
                "design": PINS["pre324.md"],
                "intervention": OTHER["ironmule/experience.py"],
                "evidence": PINS["study324.json"],
                "hypothesis": "one_scan_per_evidence_group",
                "outcome": "18_of_18_both_clocks_and_both_controls_on_local_journal",
                "ablation": "per_artifact_vs_one_transaction",
                "unresolved": "single_file_and_other_machines",
            },
            {
                "design": PINS["pre326.md"],
                "intervention": PINS["plan326.json"],
                "evidence": PINS["address327.json"],
                "hypothesis": "second_copy_cost_exceeds_both_controls",
                "outcome": "insufficient_separation",
                "ablation": "packet_switch_vs_whole_copy",
                "unresolved": "traffic_cache_contention_and_service_effects",
            },
            {
                "design": PINS["crash328a.py"],
                "design_stage": "post_hoc_recovery_test",
                "intervention": OTHER["ironmule/experience_recovery.py"],
                "evidence": PINS["crash328.json"],
                "hypothesis": "recover_after_spilled_uncommitted_evidence",
                "outcome": "independent_clone_reproduced_prior_bytes",
                "ablation": "bad_anchors_stay_unpublished",
                "unresolved": "other_journal_modes",
            },
        ],
        "report": report,
        "forecast_rejected": True,
        "skip": [*parent["skip"], "repeat_address_conditions_as_a_serving_candidate"],
        "unresolved": [*parent["unresolved"], "cache_traffic_vs_arithmetic_issue_rate"],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "metric_deltas": PINS["cases327.json"],
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "new_same_storage_arithmetic_intervention_with_whole_matrix_and_service_controls",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
