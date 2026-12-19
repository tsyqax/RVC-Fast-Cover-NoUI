#main.py
import torch
import uuid
import subprocess
import argparse
import json
import gc
import librosa
import numpy as np
import os
import re
import math
import shutil
import onnxruntime as ort

from pydub import AudioSegment
from pytubefix import YouTube
from pytubefix.cli import on_progress
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, parse_qs
from audio_separator.separator import Separator

from rvc import Config, get_vc, rvc_infer
from infer.hubert import load_hubert_model

os.environ["rmvpe_root"] = os.path.join(os.getcwd(), "assets", "rmvpe")
os.environ["RVC_CUDA_GRAPH"] = "0"

try:
    torch.multiprocessing.set_start_method('spawn', force=True)
    print("spawn")
except RuntimeError as e:
    print(f"{e}")

def songload():
  try:
    with open('songs.json', 'r') as file:
      songs_data = json.load(file)
      if not songs_data or isinstance(songs_data, list):
        return {}
      return songs_data

  except FileNotFoundError:
    with open('songs.json', 'w') as file:
      initdata = {}
      json.dump(initdata, file, indent=2)
      return {}

def songsave(data_to_update):
  try:
    with open('songs.json', 'w') as file:
      json.dump(data_to_update, file, indent=2)
  except Exception as e:
     print(f"ERROR: {e}")

songs = songload()

def str2bool(v):
  if isinstance(v, bool):
    return v
  if v.lower() in ('yes', 'true', 't', 'y', '1'):
    return True
  elif v.lower() in ('no', 'false', 'f', 'n', '0'):
    return False
  else:
    raise argparse.ArgumentTypeError('Boolean value expected.')

available_prd = ['CUDAExecutionProvider', 'CPUExecutionProvider']

# input / songname.mp3

# input -> seperate -> pitch -> rvc(vocal_only) -> merge -> output
# keep: seperate only (many time)

# pitch / pitch_inst.mp3
# pitch / pitch_vocal.mp3

# output format = output/ song_id / song_name (rvc model).mp3

def pick_stem(files, stem):
  tag = lambda f: (re.findall(r"\(([^)]*)\)", os.path.basename(f)) or [""])[-1].lower()
  picked = next((f for f in files if tag(f) == stem.lower()), files[0])
  other = next(f for f in files if f != picked)
  return picked, other

def sep_song_v2(song_path, vocal_output_path, inst_output_path, chorus_out_path, keep_dir, final_output_dir, song_filename, pitch_other, chorus_mode=0):
  print(f"[SEP] Separation started, Mode: {chorus_mode}")
  MAIN_SEP_MODEL = "UVR-MDX-NET-Voc_FT"
  CHORUS_SEP_MODEL = "UVR_MDXNET_KARA_2"  

  sep_path = os.path.join(os.getcwd(), 'separated', 'uvr5_mdx')
  os.makedirs(sep_path, exist_ok=True)
  
  separator = Separator(output_dir=sep_path, output_format="WAV", model_file_dir=os.path.join(os.getcwd(), "assets", "mdx", "models", "MDXNet"), log_level=30)
  
  # 1st separate
  #separator.output_names = {"Vocals": "sep_vocal_mixed", "Instrumental": "sep_inst"}
  separator.load_model(model_filename=f"{MAIN_SEP_MODEL}.onnx")
  vocal_mixed, instis = pick_stem(separator.separate(song_path), "Vocals")
  
  vocal_mixed = os.path.join(sep_path, vocal_mixed)
  instis = os.path.join(sep_path, instis)
  
  print(f"vocal_mixed: {vocal_mixed}")
  print(f"instis: {instis}")

  shutil.copy2(instis, os.path.join(keep_dir, "sep_inst.wav"))
  shutil.copy2(vocal_mixed, os.path.join(keep_dir, "sep_vocal_mixed.wav"))
  pitch_song_new(instis, inst_output_path, pitch_other, os.path.join(final_output_dir, f"{song_filename}_Inst.mp3"))
  
  if chorus_mode == 0:
    shutil.copy2(vocal_mixed, vocal_output_path)

  # 2st separate
  #separator.output_names = {"Vocals": "sep_vocal", "Instrumental": "sep_chorus"}
  separator.load_model(model_filename=f"{CHORUS_SEP_MODEL}.onnx")
  main_vocal, chorus_sound = pick_stem(separator.separate(vocal_mixed), "Vocals")
  os.remove(vocal_mixed)
  
  main_vocal = os.path.join(sep_path, main_vocal)
  chorus_sound = os.path.join(sep_path, chorus_sound)
  
  print(f"main_vocal: {main_vocal}")
  print(f"chorus_sound: {chorus_sound}")
  
  shutil.copy2(main_vocal, os.path.join(keep_dir, "sep_vocal.wav"))
  shutil.copy2(chorus_sound, os.path.join(keep_dir, "sep_chorus.wav"))

  if chorus_mode >= 2:
    shutil.move(chorus_sound, chorus_out_path) # merge
    shutil.move(main_vocal, vocal_output_path)
  elif chorus_mode == 1:
    shutil.move(main_vocal, vocal_output_path)
    os.remove(chorus_sound)
  else:
    os.remove(chorus_sound)

  print(f"[SEP] Separation is Done.")

def pitch_song_new(input_pitch, output_pitch, pitch_sgs, final_output):
  # 삼겹살 * 1.2 = 반키 # (samgyeopsal * 1.2 = semiton)
  # 10 삼겹살 = 1 옥타브 # (10 samgyeopsal = 1 octarve)
  
  print("[PITCH] Pitch start")
  
  if pitch_sgs == 0:
    shutil.copy2(input_pitch, output_pitch)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "warning", "-i", input_pitch, "-codec:a", "libmp3lame", "-b:a", "320k", "-y", final_output], check=True)
    print(f"[PITCH] Skip, no need change")
    return

  try:
    probe_cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "default=noprint_wrappers=1:nokey=1", input_pitch]
    orig_sr = int(subprocess.check_output(probe_cmd).decode().strip())

    pitch_factor = 2 ** (pitch_sgs / 10)
    inv_factor = 1.0 / pitch_factor
    atempo_filters = []
    while inv_factor > 2.0:
      atempo_filters.append("atempo=2.0")
      inv_factor /= 2.0
    while inv_factor < 0.5:
      atempo_filters.append("atempo=0.5")
      inv_factor /= 0.5
    atempo_filters.append(f"atempo={inv_factor}")

    filter_string = f"asetrate={orig_sr}*{pitch_factor},{','.join(atempo_filters)},aresample={orig_sr}:resampler=soxr:precision=28"
    
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "warning", "-i", input_pitch, "-filter:a", filter_string, "-y", output_pitch], check=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "warning", "-i", output_pitch, "-codec:a", "libmp3lame", "-b:a", "320k", "-y", final_output], check=True)
    print(f"[PITCH] Changing to {pitch_sgs} sgs is done.")
  except Exception as e:
    print(f"[PITCH] Error, due to {e}")
    raise

# Refactor 2
def rvc_song(rvc_index_path, rvc_model_path, index_rate, input_path, output_path, pitch_change, f0_method, filter_radius, rms_mix_rate, protect, crepe_hop_length):
  device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
  config = Config(device, True)
  
  #hubert_model = load_hubert(device, config.is_half, os.path.join(os.getcwd(), 'infers', 'hubert_base.pt'))
  hubert_model = load_hubert_model(device, is_half=config.is_half) 
  cpt, version, net_g, tgt_sr, vc = get_vc(device, config.is_half, config, rvc_model_path)

  rvc_infer(rvc_index_path, index_rate, input_path, output_path, pitch_change, f0_method, cpt, version, net_g, filter_radius, tgt_sr, rms_mix_rate, protect, crepe_hop_length, vc, hubert_model, rvc_model_path)

  del hubert_model, cpt
  gc.collect()

def new_merge_song(vocal_path, inst_path, chorus_path, output_path, vocal_sound, other_sound, sep_mode, chorus_mode):
  mixed_audio = None
  #audio_length = min(librosa.get_duration(filename=vocal_path), librosa.get_duration(filename=inst_path)) # sec
  use_chorus = (sep_mode is True and chorus_mode >= 2 and chorus_path and os.path.exists(chorus_path))
  
  try:
    v_vol = vocal_sound / 100
    i_vol = other_sound / 100 * 0.8 # inst trim
    c_vol = i_vol * 1.05

    if sep_mode is True and other_sound > 0:
      if use_chorus:
        filter_str = f"[0:a]aresample=44100:resampler=soxr,volume={v_vol}[v]; [1:a]aresample=44100:resampler=soxr,volume={i_vol}[i]; [2:a]aresample=44100:resampler=soxr,volume={c_vol}[c]; [v][i][c]amix=inputs=3:duration=longest:normalize=0,alimiter=limit=0.97:attack=5:release=50:level=0"
        merge_command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-i", vocal_path, "-i", inst_path, "-i", chorus_path, "-filter_complex", filter_str, "-codec:a", "libmp3lame", "-b:a", "320k", "-y", output_path]
      else:
        filter_str = f"[0:a]aresample=44100:resampler=soxr,volume={v_vol}[v]; [1:a]aresample=44100:resampler=soxr,volume={i_vol}[i]; [v][i]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.97:attack=5:release=50:level=0"
        merge_command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-i", vocal_path, "-i", inst_path, "-filter_complex", filter_str, "-codec:a", "libmp3lame", "-b:a", "320k", "-y", output_path]
    else:
      filter_str = f"aresample=44100:resampler=soxr,volume={v_vol},alimiter=limit=0.97:attack=5:release=50:level=0"
      merge_command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-i", vocal_path, "-filter:a", filter_str, "-codec:a", "libmp3lame", "-b:a", "320k", "-y", output_path]

    subprocess.run(merge_command, check=True)
    print("[MERGE] Done.")

  except Exception as e:
    print(f"[MERGE] Error, due to {e}")
    raise

# Refactor 260902
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AI RVC COVER', add_help=True)
    parser.add_argument('-in', '--input', type=str, required=True, help='SONG (URL OR DIRECTORY)')
    parser.add_argument('-rvc', '--rvc-name', type=str, required=True, help='RVC MODEL NAME')
    parser.add_argument('-p1', '--pitch-vocal', type=float, default=0, help='VOCAl PITCH CHANGE')
    parser.add_argument('-p2', '--pitch-other', type=float, default=0, help='OTHER PITCH CHANGE')
    parser.add_argument('-sep', '--sep-mode', type=str2bool, default=True, help='SEPERATE ON OFF')
    parser.add_argument('-irate', '--index-rate', type=float, default=0.75, help='INDEX RATE')
    parser.add_argument('-rms', '--rms-rate', type=float, default=0.8, help='RMS RATE')
    parser.add_argument('-algo', '--rvc-method', type=str, default='rmvpe', help='RVC METHOD')
    parser.add_argument('-s1', '--vocal-sound', type=int, default=100, help='VOCAL SOUND')
    parser.add_argument('-s2', '--other-sound', type=int, default=80, help='OTHER SOUND')
    parser.add_argument('-chr', '--chorus-mode', type=int, default=0, choices=[0, 1, 2, 3], help='CHOURS SPERATE')
    
    # BooleanOptionalAction
    args = parser.parse_args()

    global sep_mode, exist_check, parrel_mode
    sep_mode = args.sep_mode
    chorus_mode = args.chorus_mode # 0 = no sep, 1 = sep + discard, 2 = sep + merge, 3 = sep + infer
    exist_check = False
    yt_mode = False

    song_name = '000'
    song_ext = 'mp3'
    song_id = 'no_seperate'

    pitch_vocal = args.pitch_vocal
    pitch_other = args.pitch_other
    vocal_sound = args.vocal_sound
    other_sound = args.other_sound

    input_dir = os.path.join(os.getcwd(), 'input')
    merge_dir = os.path.join(os.getcwd(), 'to_merge')
    rvc_dir = os.path.join(os.getcwd(), 'to_rvc')

    os.makedirs(input_dir, exist_ok=True)

    rvc_output_path = os.path.join(merge_dir, 'mer_vocal.wav')
    rvc_chorus_path = os.path.join(merge_dir, 'mer_chorus.wav')
    inst_target = os.path.join(merge_dir, 'mer_inst.wav')
    chorus_target = os.path.join(merge_dir, 'mer_chorus.wav')
    vocal_target = os.path.join(rvc_dir, 'rvc_vocal.wav')

    # input (copy)
    if 'https://' in args.input or 'http://' in args.input: # yt
      try:
        yt_url = urlparse(args.input)
        song_name = parse_qs(yt_url.query).get('v', [yt_url.path.split('/')[-1]])[0]
      except:
        song_name = 'default_id'
      
      yt = YouTube(args.input, on_progress_callback=on_progress, client='MWEB')
      ys = yt.streams.get_audio_only()
      ys.download(output_path='input', filename=f'{song_name}.m4a')
      yt_mode = True
      song_ext = 'm4a'

    else: # drive
      song_file = os.path.basename(args.input)
      try:
        song_name = os.path.splitext(os.path.basename(args.input))[0]
      except:
        song_name = song_file
      song_ext = os.path.basename(args.input).split('.')[-1]
      shutil.copy2(args.input, f'input/{song_file}')
    song_filename = song_name
    
    try:
      song_id = songs[str(song_name)]
      exist_check = os.path.exists(os.path.join(os.getcwd(), 'keep', song_id, 'sep_inst.wav'))
      print(f"found Key: {song_id}")
    except KeyError:
      song_id = str(uuid.uuid4()).split('-')[0]
      print(f"NO ID... set ID to {song_id}")
    except Exception as e:
      print(f"ERR: {e}")
  
    input_path = os.path.join(input_dir, f'{song_name}.{song_ext}')
    output_dir = os.path.join(os.getcwd(), 'output', song_id)
    keep_dir = os.path.join(os.getcwd(), 'keep', song_id)
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(merge_dir, exist_ok=True)
    os.makedirs(rvc_dir, exist_ok=True)

    output_path2 = os.path.join(output_dir, f"{song_name} ({args.rvc_name}).mp3")
    
    if exist_check is True and sep_mode is True:
      print('SEPERATE PASS..')
      print(f"CHORUS_MODE: {chorus_mode}")
      if chorus_mode == 3:
        chorus_target = os.path.join(rvc_dir, 'rvc_chorus.mp3')
      if chorus_mode == 0:
        shutil.copy2(os.path.join(keep_dir, 'sep_vocal_mixed.mp3'), vocal_target)
      else:
        shutil.copy2(os.path.join(keep_dir, 'sep_vocal.mp3'), vocal_target)
      shutil.copy2(os.path.join(keep_dir, 'sep_chorus.mp3'), chorus_target)
      pitch_song_new(os.path.join(keep_dir, 'sep_inst.mp3'), inst_target, pitch_other, os.path.join(output_dir, f"{song_filename}_Inst.wav"))
  
    elif sep_mode is False:
      print("SEPERATE FALSE..")
      vocal_target = input_path
    else:
      os.makedirs(keep_dir, exist_ok=True)
      if chorus_mode == 3:
        chorus_target = os.path.join(rvc_dir, 'rvc_chorus.wav')
      sep_song_v2(input_path, vocal_target, inst_target, chorus_target, keep_dir, output_dir, song_filename, pitch_other, chorus_mode)
    
    if sep_mode is True:
      songs[song_name] = song_id
      songsave(songs)
    
    rvc_index_path = ''
    rvc_vocal_path = ''
    rvc_models_dir = os.path.join(os.getcwd(), 'models')
    rvc_models_path = os.path.join(rvc_models_dir, args.rvc_name)
    for filename in os.listdir(rvc_models_path):
      if filename.endswith(".index"):
        rvc_index_path = os.path.join(rvc_models_path, filename)
        break

    for filename in os.listdir(rvc_models_path):
      if filename.endswith(".pth"):
        rvc_vocal_path = os.path.join(rvc_models_path, filename)
        break
    
    rvc_song(rvc_index_path, rvc_vocal_path, args.index_rate, vocal_target, rvc_output_path, pitch_vocal * 1.2, args.rvc_method, 3, args.rms_rate, 0.33, 128)
    
    if (chorus_mode == 3):
      rvc_song(rvc_index_path, rvc_vocal_path, args.index_rate, chorus_target, rvc_chorus_path, pitch_vocal * 1.2, args.rvc_method, 3, args.rms_rate, 0.33, 128)
      chorus_target = rvc_chorus_path
    
    new_merge_song(rvc_output_path, inst_target, chorus_target, output_path2, vocal_sound, other_sound, sep_mode, chorus_mode)

    print(f'DONE!!\nSAVED: {output_path2}')
