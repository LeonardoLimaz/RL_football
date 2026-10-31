"""Extract timestamped diagnostic video frames and trajectory statistics."""
import json
from pathlib import Path
import argparse

import imageio.v2 as imageio
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--opponents', nargs='+', choices=['random', 'builtin'], default=['random', 'builtin'])
    parser.add_argument('--agent-label', default='E0')
    args = parser.parse_args()
    stats = {}
    for opponent in args.opponents:
        folder = args.results / f'diagnostic_{opponent}'
        rows = [json.loads(line) for line in (folder/'trajectory.jsonl').read_text().splitlines()]
        counts = dict(frames=len(rows), near_touchline=sum(abs(r['position'][1])>.38 for r in rows),
                      shot_without_ball=sum(r['action']==12 and not r['controlled_has_ball'] for r in rows),
                      passes=sum(r['action'] in (9,10,11) for r in rows))
        stats[opponent] = counts
        reader = imageio.get_reader(args.videos/f'vs_{opponent}.mp4')
        fps = reader.get_meta_data()['fps']
        sample = reader.get_data(0)
        height, width = sample.shape[:2]
        canvas = Image.new('RGB', (2*width, 3*(height+30)), 'white')
        for i, seconds in enumerate((10,50,100,150,200,250)):
            frame = Image.fromarray(reader.get_data(round(seconds*fps)))
            x,y = (i%2)*width,(i//2)*(height+30)
            canvas.paste(frame,(x,y+30))
            ImageDraw.Draw(canvas).text((x+10,y+8),f'{args.agent_label} vs {opponent} | video {seconds}s | frame {round(seconds*fps)}',fill='black')
        reader.close()
        canvas.save(folder/'frames.jpg',quality=92)
    (args.results/'diagnostic_stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2))


if __name__ == '__main__':
    main()
