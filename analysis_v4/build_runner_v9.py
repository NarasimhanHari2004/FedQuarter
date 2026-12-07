"""Build fl_review_v9.py from the frozen fl_review_v8.py by adding an int8 wire codec.

Nothing else changes: for --wire_precision float32/float16 without --uplink_int8, v9 executes the same
code path as v8 (checked separately by rerunning a recorded v8 run under v9). Every edit below must match
exactly once, so the build fails loudly if v8 differs from the audited file.

int8 codec: blockwise symmetric linear quantization with one float32 scale (max|x|/127) per block of
--int8_bucket values (default 512). Uplink: stochastic rounding (unbiased), seeded per (run seed, round,
client) with a generator separate from the training streams. --wire_precision int8 also quantizes the
downlink: the server sends the change of its model against a reference that every client tracks
(error-compensated delta broadcast, deterministic rounding); this needs full participation.
--uplink_int8 alone quantizes only the uplink and keeps the stateless downlink of --wire_precision.
"""
import hashlib
from pathlib import Path

EXP = Path(__file__).resolve().parents[1] / 'major_revision' / 'experiments'
src = (EXP / 'fl_review_v8.py').read_text()
assert hashlib.sha256(src.encode()).hexdigest().startswith('c941a9be'), 'unexpected v8 source'

EDITS = [
    # 1. provenance
    ('# Reviewer response, recovered v8. Original v6 evidence is unchanged.\n',
     '# Reviewer response, recovered v8. Original v6 evidence is unchanged.\n'
     '# v9 = v8 + int8 wire codec (build_runner_v9.py); float32/float16 paths are unchanged.\n'),
    ('VERSION = "review-recovered-v8.0"', 'VERSION = "review-recovered-v9.0-int8"'),
    # 2. options
    ('    p.add_argument("--wire_precision",choices=["float32","float16"],default="float32")\n',
     '    p.add_argument("--wire_precision",choices=["float32","float16","int8"],default="float32")\n'
     '    p.add_argument("--uplink_int8",action="store_true",help="int8 stochastic uplink; downlink per --wire_precision")\n'
     '    p.add_argument("--int8_bucket",type=int,default=512)\n'),
    # 3. validation
    ('    if args.aggregation == "gap" and args.method != "proposed":\n'
     '        raise ValueError("Gap aggregation is exposed only for the proposed-method ablation.")\n',
     '    if args.aggregation == "gap" and args.method != "proposed":\n'
     '        raise ValueError("Gap aggregation is exposed only for the proposed-method ablation.")\n'
     '    if args.wire_precision == "int8" or args.uplink_int8:\n'
     '        if args.method != "fedavg":\n'
     '            raise ValueError("The int8 codec is defined for dense FedAvg exchanges only.")\n'
     '        if not 1 <= args.int8_bucket <= 65535:\n'
     '            raise ValueError("int8_bucket must be in [1, 65535].")\n'
     '    if args.wire_precision == "int8" and args.participation < 1:\n'
     '        raise ValueError("Two-way int8 needs every client to track the broadcast reference (full participation).")\n'),
    # 4. codec description enters the run identity
    ('    identity = digest(metadata)\n',
     '    if args.wire_precision == "int8" or args.uplink_int8:\n'
     '        metadata["wire_codec"] = INT8_NOTE\n'
     '    identity = digest(metadata)\n'),
    # 5. reference state for the two-way delta broadcast, restored on resume
    ('            "gamma": 0.0, "history": [], "setup": {},\n',
     '            "gamma": 0.0, "history": [], "setup": {},\n'
     '            "ref": torch.zeros_like(global_vector) if args.wire_precision == "int8" else None,\n'),
    ('                          "server_mask", "dst_masks", "prior_initial", "prior_last", "prior_personalized"):\n',
     '                          "server_mask", "dst_masks", "prior_initial", "prior_last", "prior_personalized", "ref"):\n'),
    # 6. downlink
    ('            down_packet = encode_exchange(global_vector, down_positions, precision=args.wire_precision)\n'
     '            # Decode the actual payload used for the simulated local download.\n'
     '            downloaded, _ = decode_exchange(down_packet, device)\n',
     '            if args.wire_precision == "int8":\n'
     '                # Error-compensated delta broadcast against the reference every client tracks.\n'
     '                down_packet = encode_int8(global_vector - state["ref"], args.int8_bucket)\n'
     '                delta_down, _ = decode_exchange(down_packet, device)\n'
     '                state["ref"] = state["ref"] + delta_down\n'
     '                downloaded = state["ref"]\n'
     '            else:\n'
     '                down_packet = encode_exchange(global_vector, down_positions, precision=args.wire_precision)\n'
     '                # Decode the actual payload used for the simulated local download.\n'
     '                downloaded, _ = decode_exchange(down_packet, device)\n'),
    # 7. uplink
    ('                else:\n'
     '                    packet=encode_exchange(transmitted,positions,gap if args.method=="proposed" else None,args.wire_precision)\n'
     '                    update,received_gap=decode_exchange(packet,device)\n',
     '                elif args.uplink_int8 or args.wire_precision=="int8":\n'
     '                    quant_rng=torch.Generator().manual_seed(local_seed(seed, t + 1, i) ^ 0x51A7)\n'
     '                    packet=encode_int8(transmitted,args.int8_bucket,quant_rng)\n'
     '                    update,received_gap=decode_exchange(packet,device)\n'
     '                else:\n'
     '                    packet=encode_exchange(transmitted,positions,gap if args.method=="proposed" else None,args.wire_precision)\n'
     '                    update,received_gap=decode_exchange(packet,device)\n'),
    # 8. server update: the exact server model keeps the broadcast residual (error compensation)
    ('                state["global"] = downloaded + beta * aggregate\n',
     '                state["global"] = (global_vector + beta * aggregate if args.wire_precision == "int8"\n'
     '                                   else downloaded + beta * aggregate)\n'),
    # 9. codec
    ('def decode_exchange(packet,device):\n'
     '    if packet[:4]!=b"FP16":return decode_packet(packet,device)\n',
     'INT8_NOTE = ("int8: blockwise symmetric linear quantization, one float32 scale (max|x|/127) per block of int8_bucket values; "\n'
     '             "uplink stochastic rounding seeded per run seed, round and client; two-way mode sends the error-compensated "\n'
     '             "change of the server model against a reference every client tracks (deterministic rounding)")\n'
     '\n'
     'def encode_int8(vector, bucket, generator=None):\n'
     '    x=vector.detach().to("cpu",torch.float32).contiguous().view(-1)\n'
     '    if not torch.isfinite(x).all(): raise FloatingPointError("Nonfinite int8 packet input")\n'
     '    dim=x.numel(); blocks=(dim+bucket-1)//bucket\n'
     '    padded=torch.zeros(blocks*bucket,dtype=torch.float32); padded[:dim]=x; padded=padded.view(blocks,bucket)\n'
     '    scale=padded.abs().amax(dim=1)/127.0\n'
     '    y=padded/torch.where(scale>0,scale,torch.ones_like(scale))[:,None]\n'
     '    q=torch.round(y) if generator is None else torch.floor(y+torch.rand(y.shape,generator=generator))\n'
     '    q=q.clamp_(-127,127).to(torch.int8).view(-1)[:dim]\n'
     '    return (HEADER.pack(b"INT8",1,int(generator is not None),bucket,dim,blocks)\n'
     '            +scale.numpy().astype("<f4").tobytes()+q.numpy().tobytes())\n'
     '\n'
     'def decode_int8(packet,device):\n'
     '    magic,kind,stochastic,bucket,dim,blocks=HEADER.unpack_from(packet)\n'
     '    assert magic==b"INT8" and kind==1 and stochastic in (0,1) and bucket>0\n'
     '    assert blocks==(dim+bucket-1)//bucket and len(packet)==24+4*blocks+dim\n'
     '    scale=np.frombuffer(packet,dtype="<f4",count=blocks,offset=24)\n'
     '    q=np.frombuffer(packet,dtype=np.int8,count=dim,offset=24+4*blocks).astype(np.float32)\n'
     '    return torch.from_numpy(q*np.repeat(scale,bucket)[:dim]).to(device),None\n'
     '\n'
     'def decode_exchange(packet,device):\n'
     '    if packet[:4]==b"INT8":return decode_int8(packet,device)\n'
     '    if packet[:4]!=b"FP16":return decode_packet(packet,device)\n'),
]
out = src
for old, new in EDITS:
    assert out.count(old) == 1, ('edit target not unique', old[:80])
    out = out.replace(old, new)
(EXP / 'fl_review_v9.py').write_text(out)
print('v9 written:', hashlib.sha256(out.encode()).hexdigest()[:16], 'edits:', len(EDITS))
