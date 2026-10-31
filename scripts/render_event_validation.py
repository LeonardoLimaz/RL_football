"""Render selected recorded D4 actions and verify replay state alignment."""
import json
from pathlib import Path
import sys
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from arena.match import _make_engine
from core.file_io import atomic_write_json
from scripts.validate_event_counterfactuals import register_fixtures


def main():
    register_fixtures()
    root=Path('results/d4_event_validation')
    out=root/'replays'
    out.mkdir(exist_ok=True)
    selected=[(root,'close_shoot_left_17',[1,7,8,10,12,13],30,0),
              (root,'pass_script_left_17',[6,9,14,19,28,37],60,0),
              (root/'assist_fixtures','assist_empty_left_17',[6,9,20,28,39,53],70,0),
              (root,'match_script_right_29',[338,342,348,351,356,362],370,332)]
    for folder,name,frames,limit,start in selected:
        if (out/(name+'.json')).exists() and json.loads((out/(name+'.json')).read_text())['frames']==frames:
            continue
        case=json.loads((folder/(name+'.json')).read_text())
        rows=[json.loads(s) for s in (folder/(name+'.jsonl')).read_text().splitlines()][:limit]
        left=case['side']=='left'
        env=_make_engine(int(left),int(not left),case['seed'],case['scenario'],True,None)
        samples=[]
        max_error=0.
        try:
            raw=env.reset()[0]
            if start:
                # Advance the long prefix without rendering; enable only the clip.
                env.unwrapped.disable_render()
            with imageio.get_writer(str(out/(name+'.mp4')),fps=10,macro_block_size=1) as writer:
                for row in rows:
                    for key in ('ball','ball_direction','left_team','right_team','score','active','ball_owned_team','ball_owned_player'):
                        error=float(np.max(np.abs(np.asarray(raw[key])-np.asarray(row['before'][key]))))
                        max_error=max(max_error,error)
                        assert error<=1e-6, (name,row['step'],key,error)
                    obs,_,done,_=env.step([row['action']])
                    raw=obs[0]
                    if row['step'] < start:
                        if done:
                            raise AssertionError('Episode ended before the selected clip')
                        continue
                    frame=Image.fromarray(np.asarray(env.render(mode='rgb_array'),dtype=np.uint8))
                    text=f"step {row['step']} | action {row['action']} | active {row['before']['active']} | owner {raw['ball_owned_team']}:{raw['ball_owned_player']}"
                    draw=ImageDraw.Draw(frame)
                    draw.rectangle((0,0,frame.width,22),fill='black')
                    draw.text((5,5),text,fill='white')
                    writer.append_data(np.asarray(frame))
                    if row['step'] in frames:
                        samples.append(frame.copy())
                    if done:
                        break
            canvas=Image.new('RGB',(2*samples[0].width,3*samples[0].height),'white')
            for i,frame in enumerate(samples[:6]):
                canvas.paste(frame,((i%2)*frame.width,(i//2)*frame.height))
            canvas.save(out/(name+'.jpg'),quality=93)
            atomic_write_json(out/(name+'.json'),dict(case=name,frames=frames,max_replay_error=max_error,
                                                     steps=len(rows),source_sha256=case['sha256']))
            print(f'Rendered {name}; max replay difference {max_error}',flush=True)
        finally:
            env.close()


if __name__=='__main__':
    main()
