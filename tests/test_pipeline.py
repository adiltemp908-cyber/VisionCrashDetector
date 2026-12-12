import csv
import json
import tempfile
import unittest
from pathlib import Path

from crashdetector.storage import configure, local, write_json

configure()
import av
import numpy as np
from transformers import VideoMAEConfig, VideoMAEForVideoClassification

from crashdetector.data import group_rows, partition, reviewed_rows
from crashdetector.metrics import choose_threshold, decision, report
from crashdetector.model import evaluate, predict, train
from crashdetector.refine import timing_rows
from crashdetector.video import decode


def make_clip(path, seed, times=None):
    from fractions import Fraction
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w") as output:
        stream = output.add_stream("mpeg4",rate=10)
        stream.width,stream.height,stream.pix_fmt = 48,32,"yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1,10)
        for timestamp in times if times is not None else range(12):
            pixels = rng.integers(0,256,(32,48,3),dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels,format="rgb24")
            frame.pts, frame.time_base = timestamp,Fraction(1,10)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


class PipelineTests(unittest.TestCase):
    def test_near_miss_calibration_preserves_ties(self):
        from crashdetector.near_miss import paired_point, locked_stats
        rows = [dict(label="crash",tags=[]),dict(label="crash",tags=[]),
                dict(label="no_crash",tags=["near_miss"]),dict(label="no_crash",tags=[])]
        previous = locked_stats(rows,[.8,.3,.7,.1],.5)
        scores = [.7,.7,.3,.3]
        point,_,improved = paired_point(rows,scores,previous,1.)
        self.assertTrue(improved)
        self.assertEqual(point,locked_stats(rows,scores,point["threshold"]))
        self.assertEqual((point["caught"],point["near_miss_false_alarms"]),(2,0))

    def test_contact_prefix_and_motion_features(self):
        import torch
        from crashdetector.contact import ContactWindows
        from crashdetector.motion import motion_descriptor
        from crashdetector.video import Clip
        net = ContactWindows(8).eval()
        values = torch.randn(1, 7, 8)
        prefix = torch.tensor([[True, True, True, False, False, False, False]])
        torch.testing.assert_close(net(values,prefix)[:,:3],net(values[:,:3],prefix[:,:3]))
        frame = np.random.default_rng(12).integers(0,255,(96,96,3),dtype=np.uint8)
        times = np.arange(8)/8
        static = motion_descriptor(Clip(np.stack([frame]*8),times,1.))
        motion = motion_descriptor(Clip(np.stack([np.roll(frame,i,axis=1) for i in range(8)]),times,1.))
        self.assertEqual(static.shape,(75,))
        self.assertTrue(np.isfinite(motion).all())
        self.assertGreater(motion[4], static[4]+.5)
        np.testing.assert_array_equal(motion_descriptor(Clip(frame[None],np.array([0.]),.05)),np.zeros(75))

    def test_temporal_training_and_inference_scores_match(self):
        import torch
        from crashdetector.temporal import ClipHead, descriptor, evidence_logits, kernel_matrix
        device = torch.device("cpu")
        generator = torch.Generator().manual_seed(3)
        features = [torch.randn(n, 4, generator=generator) for n in (1, 7, 3)]
        head = ClipHead(width=4, support_count=2, neural_weight=.5).eval()
        head.scale.copy_(torch.linspace(.2, 2., 12))
        head.vectors.copy_(torch.stack([descriptor(x) for x in features[:2]]) / head.scale)
        head.coef.copy_(torch.tensor([1., -.5]))
        head.bias.fill_(.13)
        x = torch.stack([descriptor(f) for f in features]) / head.scale
        kernels = torch.from_numpy(kernel_matrix(x, head.vectors, device))
        reference = .5 * evidence_logits(head.evidence, features, device) + kernels @ head.coef + head.bias
        actual = torch.stack([head(f) for f in features])
        torch.testing.assert_close(reference, actual)

    def test_timing_controls_stay_in_parent_split(self):
        rows=[dict(path=str(i),source="CCD",label="crash",impact=3.,duration=5.,split=s)
              for i,s in enumerate(("train","train","selection","threshold","internal","external"))]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"reviews.csv"
            path.write_text("path,split,start,stop,label\n0,train,0,2,no_crash\n1,train,0,2,ambiguous\n"
                            "2,selection,0,2,no_crash\n3,train,0,2,no_crash\n4,internal,0,2,no_crash\n"
                            "5,external,0,2,no_crash\n",encoding="utf8")
            pairs,controls=timing_rows(rows,path)
            self.assertEqual(set(pairs),{"0"})
            self.assertEqual([(r["path"],r["split"]) for r in controls],[("0","train"),("2","selection")])
            self.assertTrue(all(r["impact"] is None and r["duration"]==2 for r in controls))
    def test_threshold_and_abstention(self):
        rows = [dict(label="crash",score=.8),dict(label="crash",score=.3),dict(label="no_crash",score=.4)]
        self.assertEqual(choose_threshold(rows)["threshold"],.3)
        self.assertTrue(decision(.3,.5,.3)["crash_detected"])
        self.assertEqual(decision(.3,.5,.3)["involvement"],"unknown")
        self.assertIsNone(decision(.29,.9,.3)["involvement"])
        with self.assertRaises(ValueError):
            choose_threshold(rows[:2])

    def test_temporal_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"clip.mp4"
            make_clip(path,1,[0,1,2,7,11,17,26])
            clip = decode(path,32)
            self.assertTrue(np.allclose(clip.times,[0,.1,.2,.7,1.1,1.7,2.6]))
            windows = list(clip.windows(2,16))
            self.assertTrue(np.array_equal(windows[0][1][0],clip.frames[0]))
            self.assertTrue(np.array_equal(windows[-1][1][-1],clip.frames[-1]))
            self.assertTrue(np.array_equal(list(clip.windows(4))[0][1][-2],clip.frames[-1]))
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"Unreadable"):
                decode(path)

    def test_leakage(self):
        rows = [dict(group=str(i),sha256=str(i),fingerprints=[],external=False,
                     label="crash" if i%2 else "no_crash",involvement="own" if i%2 else None)
                for i in range(45)]
        hashes = [0x123456789abc, 0x9871234f,0xabcdef123456]
        rows[0].update(fingerprints=hashes,external=True)
        rows[1]["fingerprints"] = [h^1 for h in hashes]
        rows[2]["group"] = rows[1]["group"]
        rows[3]["sha256"] = rows[2]["sha256"]
        group_rows(rows)
        partition(rows)
        self.assertEqual([r["split"] for r in rows[:4]],["external"]+["overlap_excluded"]*3)
        self.assertEqual({r["split"] for r in rows[4:]},{"train","selection","threshold","internal"})

    def test_full_test_uses_fresh_recordings(self):
        rows=[dict(path=f"clip-{i}",recording_group=f"recording-{i//2}",external=False,
                   label="crash" if i%2 else "no_crash",involvement="own" if i%2 else None)
              for i in range(100)]
        pilot={rows[i]["path"] for i in range(0,40,2)}
        partition(rows,pilot)
        used={r["recording_group"] for r in rows if r["path"] in pilot}
        held={r["recording_group"] for r in rows if r["split"]=="internal"}
        self.assertTrue(held)
        self.assertFalse(used & held)

    def test_external_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rows.csv"
            keys = local("data/review-template.csv").read_text().strip().split(",")
            item = dict.fromkeys(keys,"")
            item.update(path="data/example.mp4",group="r1",source="DAD",terms="agreement",label="crash",
                        involvement="third_party",external="1",reviewer_a="A",reviewer_b="B",
                        vote_a="crash/own",vote_b="crash/third_party")
            def save():
                with path.open("w",newline="") as stream:
                    writer=csv.DictWriter(stream,keys)
                    writer.writeheader()
                    writer.writerow(item)
            save()
            with self.assertRaisesRegex(ValueError,"adjudication"):
                reviewed_rows(path)
            item["adjudication"]="A third reviewer confirmed both vehicles were ahead."
            save()
            self.assertTrue(reviewed_rows(path)[0]["external"])

    def test_model_round_trip(self):
        # A tiny random encoder exercises training, serialization and inference only.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            base=root/"base"
            cfg=VideoMAEConfig(hidden_size=16,num_hidden_layers=2,num_attention_heads=2,intermediate_size=32,
                               image_size=32,patch_size=8,num_frames=4,tubelet_size=2,num_labels=3)
            VideoMAEForVideoClassification(cfg).save_pretrained(base)
            write_json(base/"preprocessor_config.json",dict(image_mean=[.5]*3,image_std=[.5]*3))
            rows=[]
            from crashdetector.storage import digest
            for i in range(10):
                path=root/f"{i}.mp4"
                make_clip(path,i,range(21) if i==9 else None)
                rows.append(dict(path=str(path),sha256=digest(path),group=str(i),recording_group=str(i),
                                 duration=2.1 if i==9 else 1.2,
                                 label="crash" if i%2 else "no_crash",involvement="own" if i%2 else None,
                                 impact=.2 if i%2 else None,tags=[],split=("train","selection","threshold","external","external")[i//2]))
            rows[-1]["impact"]=1.8
            from crashdetector.model import Detector, Windows, runtime, spec_for
            import torch
            device=runtime()
            encoder=Detector.from_base(base,True).eval().to(device)
            spec=spec_for(base,encoder,2)
            original=Windows(encoder,device,spec,"",False)
            tail=Windows(encoder,device,spec,digest(base/"model.safetensors"),False,cache_blocks=1)
            with torch.no_grad():
                full=original.get(rows[0])[1]
                first=tail.get(rows[0])[1]
                restored=tail.get(rows[0])[1]
            torch.testing.assert_close(full,first)
            torch.testing.assert_close(first,restored)
            from crashdetector.regions import RegionWindows, projection_matrix
            proj = projection_matrix(cfg.hidden_size)
            region = RegionWindows(encoder,device,spec,digest(base/"model.safetensors"),proj,True)
            times,uniform,patches = region.get_regions(rows[0])
            torch.testing.assert_close(uniform,full)
            self.assertEqual(patches.shape,(len(times),2,9,cfg.hidden_size))
            mf,bundle,out=root/"manifest.json",root/"detector.pt",root/"report.json"
            write_json(mf,rows)
            result=train(mf,bundle,base,epochs=1,seconds=(2,))
            self.assertEqual(len(result["candidates"]),4)
            self.assertEqual(set(predict(rows[-1]["path"],bundle)),{"crash_detected","crash_score","involvement"})
            evaluation=evaluate(mf,bundle,out)
            self.assertEqual(evaluation["overall"]["clips"],4)
            self.assertEqual(evaluation["pre_impact_check"]["clips"],1)
            self.assertEqual(evaluation["early_impact_check"]["clips"],1)
            self.assertEqual(len(evaluation["projected_precision"]),3)
            self.assertTrue(out.exists())
            self.assertTrue(out.with_suffix(".pr.png").exists())
            from crashdetector.temporal import train_temporal
            for row in rows:
                row["source"] = "generated"
            write_json(mf, rows)
            temporal = root/"temporal.pt"
            fitted = train_temporal(mf, temporal, base=base)
            self.assertEqual(fitted["partitions"], {"train":2, "selection":2, "threshold":2})
            temporal_eval = evaluate(mf,temporal,out)
            direct = predict(rows[-1]["path"],temporal)
            self.assertAlmostEqual(direct["crash_score"],temporal_eval["clips"][-1]["score"], places=6)
            sensitive = predict(rows[-1]["path"],temporal,high_recall=True)
            self.assertEqual(sensitive["crash_detected"],
                             sensitive["crash_score"] >= fitted["high_recall"]["threshold"])
            self.assertEqual(temporal_eval["high_recall"]["threshold"],fitted["high_recall"]["threshold"])
            from crashdetector.model import save_atomic
            cfg = torch.load(temporal,weights_only=True,map_location="cpu")
            cfg.update(version=4, balanced_threshold=.5, high_recall_threshold=.7,
                       contact_head=dict(width=16,seeds=0,supports=0,motion_mix=0,weights=(1.,0.,0.)),
                       specialist=dict(sha256="test-constant-specialist",weight=1.,joint=cfg["joint"],
                                       delta={"binary.weight":torch.zeros(1,16),"binary.bias":torch.tensor([np.log(3.)])}))
            fused = root/"fused.pt"
            save_atomic(fused,cfg)
            self.assertEqual(predict(rows[-1]["path"],fused),direct)
            self.assertAlmostEqual(predict(rows[-1]["path"],fused,high_recall=True)["crash_score"],.75,places=5)
            fused_eval = evaluate(mf,fused,out)
            self.assertEqual(fused_eval["high_recall"]["overall"]["caught"],2)
            self.assertAlmostEqual(fused_eval["clips"][-1]["high_recall_score"],.75,places=5)
            from crashdetector.near_miss import NearMissHead
            from crashdetector.long_context import LongVerifier
            regional_cfg = torch.load(temporal,weights_only=True,map_location="cpu")
            regional_spec = dict(width=16,projected=16,seeds=1,supports=0,neural_weight=.5,
                                 verifier_weight=0.,miss_penalty=.25)
            region_head = NearMissHead(**regional_spec).eval()
            long_spec = dict(dimension=48,supports=1,blend=(.5,.5,.75,1.2))
            verifier = LongVerifier(**long_spec)
            regional_cfg.update(version=6,projection=proj,near_miss_head=regional_spec,long_verifier=long_spec)
            regional_cfg["state"].update({"near_miss_head."+k:v for k,v in region_head.state_dict().items()})
            regional_cfg["state"].update({"long_verifier."+k:v for k,v in verifier.state_dict().items()})
            regional_path = root/"two-durations.pt"
            save_atomic(regional_path,regional_cfg)
            test_score = evaluate(mf,regional_path,out)["clips"][-1]["score"]
            self.assertAlmostEqual(predict(rows[-1]["path"],regional_path)["crash_score"],test_score,places=5)
            write_json(mf,rows[1:])
            with self.assertRaisesRegex(ValueError,"Manifest changed"):
                evaluate(mf,bundle,out)


if __name__ == "__main__":
    unittest.main()
