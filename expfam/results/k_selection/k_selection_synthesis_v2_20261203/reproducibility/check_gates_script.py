import sys, json
sys.path.insert(0, "tools/research_audit")
which = sys.argv[1]
def load(p):
    return json.loads(open(p, "rb").read().replace(b"\r\n", b"\n").decode("utf-8"))
if which == "H":
    import run_k_nd_h as H, hashlib
    p = "reports/k_nd_sensitivity_H_20261203/protocol_H_FROZEN_r1.1.json"
    probs = H.check_protocol(load(p))
    psha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(json.dumps({"check": "H.check_protocol", "problems": probs, "protocol_file_sha_matches_record": psha.startswith("f2f45b1c")}))
else:
    import run_k_confirm_g as G, hashlib
    p = "reports/k_selection_confirmation_G_20261202/protocol_G_FROZEN.json"
    probs = G.check_protocol(load(p))
    psha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(json.dumps({"check": "G.check_protocol", "problems": probs, "protocol_file_sha_matches_record": psha.startswith("48004e8c")}))
