"""Report figures (docs/images/), drawn from TRAIN images, repository records and training logs.

No test image and no per-image hardness label is drawn. Figures that need files outside the repository say so below;
when such a file is missing, that figure is skipped and the others are still written.

  quality_groups.png        train images by estimated noise and boundary visibility (features_v3.parquet)
  segmentation_steps.png    src.het_blocks.segment step by step on one clean train image
  scene_decomposition.png   tools/fsim/fx_sim.decompose: what the degradation simulator keeps of a clean image
  degrade_ladder.png        one clean train image degraded at rising noise, next to real noisy train images
  restore_before_after.png  noisy train images and the output of src.restore (needs --restored DIR)
  reader_heldout.png        het reader vs the measured values on held-out clean train images (needs --reader)
  training_curves.png       reader and CNN training logs (needs --logs DIR)
  lb_progress.png           public RMSE of the 51 scored submissions (docs/data/submissions.csv)
  cv_vs_public.png          nested CV against public RMSE for the same files
  experiment_cv.png         CV RMSE of the base experiments by model family (experiments/*/score.json)
  group_error.png           OOF RMSE of the best experiment of each family inside the three image-quality groups
                            (aggregated over a group; train.csv is read, no per-image value is drawn)

  python tools/report_figures.py --fonts NanumGothic-Regular.ttf NanumGothic-Bold.ttf \
      --restored data_restored/train --reader B8f=data/het_cnn/b5ns_locK_fsim/het_cnn_train.parquet \
      --reader AP4f=data/het_cnn/b4ap_locK_real5/het_cnn_train.parquet --logs logs
  python tools/report_figures.py --lang en --out /tmp/figs_en ...     # English labels

DATA_DIR must hold train/, features_v3.parquet and het_blocks_train.parquet (python -m src.features --v3,
python -m src.het_blocks). The Korean labels need a Hangul font such as NanumGothic (OFL, github.com/google/fonts).
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'fsim'))
from src.common import DATA_DIR  # noqa: E402

LANG = 'ko'
OUT = os.path.join(ROOT, 'docs', 'images')
INK, MUTED, GRID_C = '#1f2328', '#59636e', '#d1d9e0'
C_CLEAN, C_MID, C_G1, C_ACC, C_WARN = '#2f6f9f', '#c18a1c', '#b4442d', '#1a7f52', '#b4442d'

T = {
    'clean': ('깨끗함', 'clean'),
    'mid': ('중간 노이즈, 경계선 보임', 'mid noise, lines visible'),
    'g1': ('노이즈 심함 (G1)', 'heavy noise (G1)'),
    'noise_sd': ('추정 노이즈 표준편차 (회색 단계)', 'estimated noise sd (grey levels)'),
    'n_images': ('train 이미지 수', 'train images'),
    'ridge_snr': ('경계선 신호 대 잡음비', 'boundary-line signal-to-noise'),
    'cut_noise': ('노이즈 기준 9.5', 'noise cut 9.5'),
    'cut_snr': ('경계선 기준 0.5', 'line cut 0.5'),
    'qg_title_a': ('노이즈 분포와 세 무리', 'Noise distribution and the three groups'),
    'qg_title_b': ('두 지표로 나눈 화질', 'Image quality on two measurements'),
    'seg_raw': ('1) 원본', '1) raw image'),
    'seg_smooth': ('2) 가우시안 평활', '2) Gaussian smoothing'),
    'seg_ridge': ('3) 경계선 응답 (Sato 필터)', '3) ridge response (Sato filter)'),
    'seg_seed': ('4) 결정립 내부 씨앗', '4) grain interior seeds'),
    'seg_ws': ('5) watershed 분할', '5) watershed labels'),
    'seg_class': ('6) 결정립 분류', '6) grain classes'),
    'cls_matrix': ('기지 결정립', 'matrix grain'),
    'cls_dark': ('어두운 상', 'dark phase'),
    'cls_pore': ('기공', 'pore'),
    'cls_border': ('가장자리에 잘린 결정립', 'cut by the image border'),
    'dec_raw': ('1) 깨끗한 train 이미지', '1) clean train image'),
    'dec_mosaic': ('2) 결정립별 밝기와 조명 곡면', '2) per-grain grey on the shading surface'),
    'dec_line': ('3) 경계선 깊이', '3) boundary-line depth'),
    'dec_pore': ('4) 기공', '4) pores'),
    'dec_render': ('5) 다시 그린 장면 (잡음 없음)', '5) re-rendered scene (no noise)'),
    'dec_final': ('6) 잡음을 더한 열화 사본', '6) degraded copy with noise'),
    'lad_sim': ('열화 시뮬레이터', 'simulator'),
    'lad_real': ('실제 train 이미지', 'real train image'),
    'lad_src': ('깨끗한 원본', 'clean source'),
    'lad_noise': ('노이즈', 'noise'),
    'rest_in': ('입력', 'input'),
    'rest_out': ('복원 결과', 'restored'),
    'rd_meas': ('깨끗한 원본에서 잰 값', 'measured on the clean original'),
    'rd_read': ('판독기가 읽은 값', 'reader output'),
    'rd_het': ('블록 크기 불균일도 (het4)', 'block-size heterogeneity (het4)'),
    'rd_logn': ('결정립 수 (log N)', 'grain count (log N)'),
    'rd_note': ('학습에 쓰지 않은 fold의 깨끗한 train 이미지', 'clean train images of the held-out fold'),
    'tc_reader': ('het 판독기 학습 손실', 'het reader training loss'),
    'tc_cnn': ('CNN 검증 RMSE (fold별)', 'CNN validation RMSE (per fold)'),
    'epoch': ('epoch', 'epoch'),
    'loss': ('손실', 'loss'),
    'tc_total': ('합계', 'total'),
    'tc_final': ('마지막 가중치로 예측 (체크포인트 선택 없음)', 'final weights predict (no checkpoint picked)'),
    'val_rmse': ('검증 RMSE', 'validation RMSE'),
    'lb_title': ('제출 순서별 Public RMSE (51회)', 'Public RMSE by submission (51 scored files)'),
    'lb_x': ('제출 순서', 'submission order'),
    'lb_best': ('그때까지의 최고점', 'best so far'),
    'lb_each': ('각 제출', 'each submission'),
    'lb_goal': ('목표 10.0', 'goal 10.0'),
    'lb_zoom': ('31번째 제출부터 확대', 'zoom from submission 31'),
    'a_het4': ('het4 보정', 'het4 correction'),
    'a_reader': ('het 판독기', 'het reader'),
    'a_loc': ('국소화 판독기', 'localised reader'),
    'a_formula': ('물리 회귀식', 'physics formula'),
    'a_honest': ('정직한 선택 (v30b)', 'honest selection (v30b)'),
    'a_under10': ('판독기 평균, 10점 돌파', 'reader average, under 10'),
    'a_final': ('최종', 'final'),
    'a_v12': ('v12: CV만 좋아짐', 'v12: better CV only'),
    'a_v31s': ('v31s: 강도만 바꿈', 'v31s: strength-only change'),
    'cp_title': ('Nested CV와 Public RMSE', 'Nested CV against public RMSE'),
    'cp_x': ('nested CV RMSE (train 500장)', 'nested CV RMSE (500 train images)'),
    'cp_y': ('Public RMSE (test 300장)', 'public RMSE (300 test images)'),
    'cp_eq': ('CV = Public', 'CV = public'),
    'ex_title': ('기본 실험의 CV RMSE (같은 5-fold)', 'CV RMSE of the base experiments (same 5 folds)'),
    'fam_feat': ('수작업 특징 + GBM·ridge', 'hand-crafted features + GBM / ridge'),
    'fam_emb': ('사전학습 임베딩 + 헤드', 'pretrained embeddings + head'),
    'fam_cnn': ('CNN 미세조정', 'CNN fine-tuning'),
    'ge_title': ('화질 무리별 OOF RMSE (계열별 최고 실험)', 'OOF RMSE by image-quality group (best experiment of each family)'),
    'ge_y': ('OOF RMSE (train, 같은 5-fold)', 'OOF RMSE (train, same 5 folds)'),
    'ex_x': ('CV RMSE (낮을수록 좋음)', 'CV RMSE (lower is better)'),
}


def t(k):
    return T[k][0 if LANG == 'ko' else 1]


def load(i):
    return np.array(Image.open(DATA_DIR / 'train' / f'{i}.png').convert('L'))


def save(fig, name, mode='RGB'):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)
    Image.open(path).convert(mode).save(path, optimize=True)
    print('wrote', path)


def tidy(a):
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        a.spines[s].set_color(GRID_C)
    a.tick_params(colors=MUTED, labelsize=9)
    a.grid(axis='y', color=GRID_C, lw=0.6, alpha=0.7)
    a.set_axisbelow(True)


def plain_log(a, ticks):
    a.set_yscale('log')
    a.set_yticks(ticks)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    a.yaxis.set_minor_formatter(NullFormatter())


def show(a, im, title, cap=None, cmap='gray', **kw):
    kw.setdefault('interpolation', 'nearest')
    a.imshow(im, cmap=cmap, **kw)
    a.set_title(title, fontsize=11, fontweight='bold', pad=5, color=INK)
    if cap:
        a.text(0.5, -0.035, cap, transform=a.transAxes, ha='center', va='top', fontsize=8.5, color=MUTED)
    a.set_xticks([]), a.set_yticks([])


def groups():
    v3 = pd.read_parquet(DATA_DIR / 'features_v3.parquet')
    tr = v3[v3.ID.str.startswith('TRAIN')].set_index('ID')
    nz, rs = tr.ic_noise, tr.ic_ridge_snr
    g = pd.Series('clean', index=tr.index)
    g[(nz >= 9.5) & (rs >= 0.5)] = 'mid'
    g[(nz >= 9.5) & (rs < 0.5)] = 'g1'      # pipeline/d1011/N4/g1/g1core.py: G1 = noise >= 9.5 and ridge snr < 0.5
    return tr, g


# ------------------------------------------------------------------------------------------------ image quality
def fig_quality():
    tr, g = groups()
    col = {'clean': C_CLEAN, 'mid': C_MID, 'g1': C_G1}
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.3))
    bins = np.arange(4, 21.01, 0.5)
    a = ax[0]
    a.hist([tr.ic_noise[g == k] for k in col], bins=bins, stacked=True, color=list(col.values()),
           label=[f'{t(k)} ({(g == k).sum()})' for k in col], edgecolor='white', lw=0.4)
    a.axvline(9.5, color=INK, lw=1, ls='--')
    a.text(9.7, a.get_ylim()[1] * 0.93, t('cut_noise'), fontsize=9, color=INK)
    a.set_xlabel(t('noise_sd'), fontsize=10, color=INK), a.set_ylabel(t('n_images'), fontsize=10, color=INK)
    a.set_title(t('qg_title_a'), fontsize=12, fontweight='bold', color=INK)
    a.legend(frameon=False, fontsize=9.5, loc='upper right', bbox_to_anchor=(1.0, 0.86))
    tidy(a)
    a = ax[1]
    for k in col:
        m = g == k
        a.scatter(tr.ic_noise[m], tr.ic_ridge_snr[m], s=13, color=col[k], alpha=0.75, lw=0, label=t(k))
    plain_log(a, [0.05, 0.1, 0.2, 0.5, 1, 2])
    a.axvline(9.5, color=INK, lw=1, ls='--'), a.axhline(0.5, color=INK, lw=1, ls='--')
    a.text(20.3, 0.53, t('cut_snr'), fontsize=9, color=INK, ha='right', va='bottom')
    a.set_xlabel(t('noise_sd'), fontsize=10, color=INK), a.set_ylabel(t('ridge_snr'), fontsize=10, color=INK)
    a.set_title(t('qg_title_b'), fontsize=12, fontweight='bold', color=INK)
    tidy(a)
    a.grid(axis='x', color=GRID_C, lw=0.6, alpha=0.7)
    fig.tight_layout(w_pad=2.5)
    save(fig, 'quality_groups.png')


# ------------------------------------------------------------------------------------------------ segmentation
def fig_segmentation(i='TRAIN_000468'):
    from scipy import ndimage as ndi
    from skimage import filters, morphology, segmentation
    from src.het_blocks import grain_table, segment, shading_norm
    im = load(i).astype(np.float32)
    sm = ndi.gaussian_filter(im, 1.0)
    r = filters.sato(sm, sigmas=(1.0, 1.5), black_ridges=True, mode='reflect')
    interior = ndi.binary_opening(~(r > filters.threshold_otsu(r) * 0.6), structure=morphology.disk(1))
    sm2, ws = segment(im)
    g = grain_table(sm2, ws)
    sn = shading_norm(g)
    pore = (sn < 0.68) & (g.area.values < 600)
    dark = (sn < 0.93) & ~pore
    cls = np.zeros(ws.max() + 1, int)                       # 0 matrix, 1 dark, 2 pore, 3 border-cut matrix
    cls[g.label.values[g.border.values & ~dark & ~pore]] = 3
    cls[g.label.values[dark]] = 1
    cls[g.label.values[pore]] = 2
    bd = segmentation.find_boundaries(ws, mode='inner')
    rng = np.random.default_rng(7)
    pal = rng.uniform(0.25, 0.95, (ws.max() + 1, 3))
    lab_rgb = pal[ws]
    lab_rgb[bd] = 0.1
    cmap4 = np.array([[0.86, 0.88, 0.90], [0.18, 0.44, 0.62], [0.71, 0.27, 0.18], [0.76, 0.54, 0.11]])
    cls_rgb = cmap4[cls[ws]]
    cls_rgb[bd] = 1.0
    fig, ax = plt.subplots(2, 3, figsize=(11.4, 8.1))
    show(ax[0, 0], im, t('seg_raw'), vmin=0, vmax=255)
    show(ax[0, 1], sm, t('seg_smooth'), vmin=0, vmax=255)
    show(ax[0, 2], r, t('seg_ridge'), cmap='magma')
    show(ax[1, 0], interior, t('seg_seed'), cmap=ListedColormap(['#1f2328', '#e8ecef']))
    show(ax[1, 1], lab_rgb, t('seg_ws'), cmap=None)
    show(ax[1, 2], cls_rgb, t('seg_class'), cmap=None)
    names = ['cls_matrix', 'cls_dark', 'cls_pore', 'cls_border']
    hs = [plt.Rectangle((0, 0), 1, 1, fc=cmap4[k], ec=GRID_C) for k in range(4)]
    fig.legend(hs, [t(n) for n in names], loc='lower center', ncol=4, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.028))
    fig.text(0.5, 0.012, f'{i} · {int(ws.max())} grains' if LANG == 'en' else f'{i} · 결정립 {int(ws.max())}개',
             ha='center', fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=2.2, w_pad=0.8)
    save(fig, 'segmentation_steps.png')


# ------------------------------------------------------------------------------------------------ simulator
def fig_decomposition(i='TRAIN_000468', seed=3):
    import degrade_sim
    import fx_sim
    im8 = load(i)
    sc = fx_sim.decompose(im8)
    mosaic = sc['S'] * (1.0 + sc['dev'][sc['ws']])
    sim, p = degrade_sim.degrade(im8, prior='G1hi', seed=seed, scene=sc)
    quiet, _ = degrade_sim.degrade(im8, prior='G1hi', seed=seed, scene=sc, params={'noise': 0.0})
    fig, ax = plt.subplots(2, 3, figsize=(11.4, 8.0))
    show(ax[0, 0], im8, t('dec_raw'), vmin=0, vmax=255)
    show(ax[0, 1], mosaic, t('dec_mosaic'), vmin=0, vmax=255)
    show(ax[0, 2], -sc['line_raw'], t('dec_line'), cmap='magma', vmin=0, vmax=float(np.percentile(-sc['line_raw'], 99.5)))
    show(ax[1, 0], -sc['pore_map'], t('dec_pore'), cmap='magma', vmin=0)
    show(ax[1, 1], quiet, t('dec_render'), vmin=0, vmax=255)
    show(ax[1, 2], sim, t('dec_final'), vmin=0, vmax=255)
    fig.text(0.5, 0.012, i, ha='center', fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.2, w_pad=0.8)
    save(fig, 'scene_decomposition.png', 'RGB')


def fig_ladder(src='TRAIN_000291', levels=(12.0, 14.5, 17.0, 19.5)):
    import degrade_sim
    import fx_sim
    tr, g = groups()
    g1 = tr[g == 'g1']
    im8 = load(src)
    sc = fx_sim.decompose(im8)
    fig, ax = plt.subplots(2, 5, figsize=(13.2, 5.9))
    show(ax[0, 0], im8, t('lad_src'), cap=src, vmin=0, vmax=255)
    ax[1, 0].axis('off')
    for c, nz in enumerate(levels, start=1):
        sim, _ = degrade_sim.degrade(im8, prior='G1hi', seed=11 + c, scene=sc, params={'noise': float(nz)})
        show(ax[0, c], sim, f"{t('lad_sim')} · {t('lad_noise')} {nz:.1f}", vmin=0, vmax=255)
        j = (g1.ic_noise - nz).abs().idxmin()
        show(ax[1, c], load(j), f"{t('lad_real')} · {t('lad_noise')} {g1.ic_noise[j]:.1f}", cap=j, vmin=0, vmax=255)
    fig.tight_layout(h_pad=1.8, w_pad=0.6)
    save(fig, 'degrade_ladder.png', 'L')


# ------------------------------------------------------------------------------------------------ restoration
def fig_restore(rest_dir, ids=('TRAIN_000319', 'TRAIN_000277', 'TRAIN_000311', 'TRAIN_000158', 'TRAIN_000496')):
    tr, _ = groups()
    fig, ax = plt.subplots(2, len(ids), figsize=(2.64 * len(ids), 5.9))
    for c, i in enumerate(ids):
        show(ax[0, c], load(i), f"{t('rest_in')} · {t('lad_noise')} {tr.ic_noise[i]:.1f}", vmin=0, vmax=255)
        rest = np.array(Image.open(os.path.join(rest_dir, f'{i}.png')).convert('L'))
        show(ax[1, c], rest, t('rest_out'), cap=i, vmin=0, vmax=255)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    save(fig, 'restore_before_after.png', 'L')


# ------------------------------------------------------------------------------------------------ het reader
def fig_reader_heldout(readers):
    hb = pd.read_parquet(DATA_DIR / 'het_blocks_train.parquet').set_index('ID')
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.9))
    cols = [C_CLEAN, C_G1, C_MID, C_ACC]
    for k, (name, path) in enumerate(readers):
        d = pd.read_parquet(path).set_index('ID')
        d = d[d.src.str.startswith('oof')].join(hb, how='inner')
        r1 = np.corrcoef(d.het4, d.het_cnn)[0, 1]
        r2 = np.corrcoef(np.log(d.N_eff), d.logN_cnn)[0, 1]
        ax[0].scatter(d.het4, d.het_cnn, s=12, alpha=0.6, lw=0, color=cols[k], label=f'{name}  r = {r1:.2f}')
        ax[1].scatter(np.log(d.N_eff), d.logN_cnn, s=12, alpha=0.6, lw=0, color=cols[k], label=f'{name}  r = {r2:.3f}')
    for a, key in zip(ax, ('rd_het', 'rd_logn')):
        lo = min(a.get_xlim()[0], a.get_ylim()[0])
        hi = max(a.get_xlim()[1], a.get_ylim()[1])
        a.plot([lo, hi], [lo, hi], color=INK, lw=1, ls='--')
        a.set_xlim(lo, hi), a.set_ylim(lo, hi)
        a.set_xlabel(t('rd_meas'), fontsize=10, color=INK), a.set_ylabel(t('rd_read'), fontsize=10, color=INK)
        a.set_title(t(key), fontsize=12, fontweight='bold', color=INK)
        a.legend(frameon=False, fontsize=9.5, loc='upper left')
        tidy(a)
        a.grid(axis='x', color=GRID_C, lw=0.6, alpha=0.7)
    fig.text(0.5, 0.015, t('rd_note'), ha='center', fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=2.5)
    save(fig, 'reader_heldout.png')


def parse_reader_log(path):
    pat = re.compile(r'fold (\d) ep +(\d+)/\d+ loss ([\d.]+) \(block ([\d.]+) het ([\d.]+) logN ([\d.]+) within ([\d.]+) '
                     r'cell ([\d.]+)\)')
    rows = [[float(x) for x in m.groups()] for m in map(pat.search, open(path, encoding='utf-8', errors='ignore')) if m]
    return pd.DataFrame(rows, columns=['fold', 'ep', 'total', 'block', 'het', 'logN', 'within', 'cell'])


def parse_cnn_log(path):
    pat = re.compile(r'fold (\d) seed (\d) ep +(\d+)/\d+ loss ([\d.]+) lr \S+ \| val\(tta1\) ([\d.]+)')
    rows = [[float(x) for x in m.groups()] for m in map(pat.search, open(path, encoding='utf-8', errors='ignore')) if m]
    return pd.DataFrame(rows, columns=['fold', 'seed', 'ep', 'loss', 'val'])


def fig_training(log_dir, reader_log='s23_b5ns_locK_fsim.log', cnn_log='cnn_ev2s_rawnlm_degcons_gpu.log'):
    rd = parse_reader_log(os.path.join(log_dir, reader_log))
    cn = parse_cnn_log(os.path.join(log_dir, cnn_log))
    cn = cn[cn.seed == 0]
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.4))
    a = ax[0]
    m = rd.groupby('ep').mean()
    a.plot(m.index, m.total, color=INK, lw=2.2, label=t('tc_total'))
    for k, c in zip(('het', 'within', 'cell', 'block', 'logN'), (C_G1, C_MID, C_CLEAN, C_ACC, '#7a5ea8')):
        a.plot(m.index, m[k], color=c, lw=1.5, label=k)
    plain_log(a, [0.2, 0.5, 1, 2, 5])
    a.set_xlabel(t('epoch'), fontsize=10, color=INK), a.set_ylabel(t('loss'), fontsize=10, color=INK)
    a.set_title(f"{t('tc_reader')} · EfficientNet-B5 Noisy Student", fontsize=11.5, fontweight='bold', color=INK)
    a.legend(frameon=False, fontsize=9, ncol=3, loc='upper right')
    tidy(a)
    a = ax[1]
    for f, c in zip(sorted(cn.fold.unique()), (C_CLEAN, C_G1, C_MID, C_ACC, '#7a5ea8')):
        d = cn[cn.fold == f]
        a.plot(d.ep, d.val, color=c, lw=1.5, label=f'fold {int(f)}')
        a.scatter(d.ep.iloc[-1], d.val.iloc[-1], color=c, s=26, zorder=3)
    a.set_xlabel(t('epoch'), fontsize=10, color=INK), a.set_ylabel(t('val_rmse'), fontsize=10, color=INK)
    a.set_title(f"{t('tc_cnn')} · EfficientNetV2-S", fontsize=11.5, fontweight='bold', color=INK)
    a.set_ylim(12, 24.5)
    a.legend(frameon=False, fontsize=9, ncol=5, loc='upper right')
    a.text(0.985, 0.8, t('tc_final'), transform=a.transAxes, ha='right', fontsize=9, color=MUTED)
    tidy(a)
    fig.tight_layout(w_pad=2.5)
    save(fig, 'training_curves.png')


# ------------------------------------------------------------------------------------------------ submissions
def submissions():
    with open(os.path.join(ROOT, 'docs', 'data', 'submissions.csv'), encoding='utf-8') as fh:
        d = pd.DataFrame(list(csv.DictReader(fh)))
    for c in ('order', 'best_so_far'):
        d[c] = d[c].astype(int)
    for c in ('nested_cv', 'public'):
        d[c] = d[c].astype(float)
    d['tag'] = d.file.str.replace('blend_', '', regex=False)
    return d


def fig_lb():
    d = submissions()
    fig, a = plt.subplots(figsize=(11.6, 5.0))
    days = d.groupby('date').order.agg(['min', 'max'])
    for k, (day, r) in enumerate(days.iterrows()):
        if k % 2 == 0:
            a.axvspan(r['min'] - 0.5, r['max'] + 0.5, color='#f3f5f7', zorder=0)
        a.text((r['min'] + r['max']) / 2, 12.63, day[5:], ha='center', fontsize=7.8, color=MUTED)
    a.axhline(10, color=C_ACC, lw=1.2, ls='--')
    a.text(1, 9.955, t('lb_goal'), color=C_ACC, fontsize=9.5, va='top')
    a.step(d.order, d.public.cummin(), where='post', color=INK, lw=1.8, label=t('lb_best'))
    a.scatter(d.order, d.public, s=22, color=C_CLEAN, zorder=3, label=t('lb_each'))
    notes = [('v12', 'a_v12', (7.4, 12.27)), ('v19', 'a_het4', (13.0, 11.42)), ('v22', 'a_reader', (16.2, 11.2)),
             ('v24', 'a_loc', (19.3, 10.8)), ('v25', 'a_formula', (20.6, 10.52)), ('v30b', 'a_honest', (21.0, 10.34)),
             ('v31s', 'a_v31s', (28.6, 10.5))]
    for tag, key, (x, y) in notes:
        r = d[d.tag == tag].iloc[0]
        bad = key in ('a_v12', 'a_v31s')
        if bad:
            a.scatter(r.order, r.public, s=40, color=C_WARN, zorder=4)
        a.annotate(t(key), (r.order, r.public), (x, y), fontsize=9.3, color=C_WARN if bad else INK,
                   arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    a.set_xlim(0.3, 51.7), a.set_ylim(9.82, 12.76)
    a.set_xlabel(t('lb_x'), fontsize=10, color=INK), a.set_ylabel('Public RMSE', fontsize=10, color=INK)
    a.set_title(t('lb_title'), fontsize=12, fontweight='bold', color=INK)
    a.legend(frameon=False, fontsize=9.5, loc='lower left', bbox_to_anchor=(0.01, 0.2))
    tidy(a)
    # the last 21 files differ by hundredths: zoom
    z = a.inset_axes([0.6, 0.34, 0.385, 0.5])
    e = d[d.order >= 31]
    z.axhline(10, color=C_ACC, lw=1.0, ls='--')
    z.step(d.order, d.public.cummin(), where='post', color=INK, lw=1.5)
    z.scatter(e.order, e.public, s=18, color=C_CLEAN, zorder=3)
    for tag, key, (x, y), ha in (('v33xb', 'a_under10', (31.2, 9.943), 'left'), ('v40b8a4', 'a_final', (49.6, 9.932), 'right')):
        r = d[d.tag == tag].iloc[0]
        z.annotate(f"{t(key)} {r.public:.4f}", (r.order, r.public), (x, y), fontsize=8.6, color=INK, ha=ha, va='center',
                   arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))
    z.set_xlim(30.3, 51.7), z.set_ylim(9.925, 10.012)
    z.set_title(t('lb_zoom'), fontsize=9.3, color=INK, pad=3)
    tidy(z)
    z.set_xticks([31, 35, 40, 45, 51])
    z.tick_params(labelsize=8)
    for sp in z.spines.values():
        sp.set_visible(True), sp.set_color(GRID_C)
    a.indicate_inset_zoom(z, edgecolor=MUTED, lw=0.8, alpha=0.6)
    fig.tight_layout()
    save(fig, 'lb_progress.png')


def fig_cv_public():
    d = submissions()
    fig, a = plt.subplots(figsize=(6.6, 5.6))
    sc = a.scatter(d.nested_cv, d.public, c=d.order, cmap='viridis', s=30, zorder=3)
    lo, hi = 9.8, 13.1
    a.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls='--')
    a.text(12.05, 12.12, t('cp_eq'), fontsize=9, color=MUTED, rotation=38)
    for tag, key, off in (('v12', 'a_v12', (-0.95, 0.42)), ('v31s', 'a_v31s', (0.25, 0.42))):
        r = d[d.tag == tag].iloc[0]
        a.scatter(r.nested_cv, r.public, s=70, facecolors='none', edgecolors=C_WARN, lw=1.6, zorder=4)
        a.annotate(t(key), (r.nested_cv, r.public), (r.nested_cv + off[0], r.public + off[1]), fontsize=9.3,
                   color=C_WARN, arrowprops=dict(arrowstyle='-', color=C_WARN, lw=0.8))
    a.set_xlim(10.3, 13.1), a.set_ylim(9.8, 12.6)
    a.set_xlabel(t('cp_x'), fontsize=10, color=INK), a.set_ylabel(t('cp_y'), fontsize=10, color=INK)
    a.set_title(t('cp_title'), fontsize=12, fontweight='bold', color=INK)
    cb = fig.colorbar(sc, ax=a, pad=0.02)
    cb.set_label(t('lb_x'), fontsize=9.5, color=INK)
    cb.ax.tick_params(labelsize=8.5, colors=MUTED)
    tidy(a)
    a.grid(axis='x', color=GRID_C, lw=0.6, alpha=0.7)
    fig.tight_layout()
    save(fig, 'cv_vs_public.png')


def fig_experiments():
    rows = []
    for p in glob.glob(os.path.join(ROOT, 'experiments', '*', 'score.json')):
        name = os.path.basename(os.path.dirname(p))
        fam = 'fam_cnn' if name.startswith('cnn_') else 'fam_emb' if name.startswith('emb_') else 'fam_feat'
        if name.startswith(('cnn_', 'emb_', 'feat')):
            rows.append((fam, name, json.load(open(p))['cv_rmse']))
    d = pd.DataFrame(rows, columns=['fam', 'name', 'cv'])
    fams, cols = ['fam_feat', 'fam_emb', 'fam_cnn'], [C_CLEAN, C_MID, C_G1]
    rng = np.random.default_rng(3)
    fig, a = plt.subplots(figsize=(9.6, 3.9))
    for k, (f, c) in enumerate(zip(fams, cols)):
        v = d.cv[d.fam == f].values
        a.scatter(v, k + rng.uniform(-0.22, 0.22, len(v)), s=26, color=c, alpha=0.8, lw=0)
        a.plot([v.min(), v.min()], [k - 0.33, k + 0.33], color=c, lw=2)
        a.text(v.min() - 0.03, k + 0.36, f'{v.min():.2f}', ha='right', va='center', fontsize=9, color=c, fontweight='bold')
    a.set_yticks(range(3)), a.set_yticklabels([f'{t(f)} ({(d.fam == f).sum()})' for f in fams], fontsize=10, color=INK)
    a.set_ylim(-0.6, 2.6), a.invert_yaxis()
    a.set_xlabel(t('ex_x'), fontsize=10, color=INK)
    a.set_title(t('ex_title'), fontsize=12, fontweight='bold', color=INK)
    tidy(a)
    a.grid(axis='x', color=GRID_C, lw=0.6, alpha=0.7), a.grid(axis='y', visible=False)
    fig.tight_layout()
    save(fig, 'experiment_cv.png')


def fig_group_error():
    """Aggregated OOF RMSE of the best experiment of each family inside the three image-quality groups."""
    tr, g = groups()
    y = pd.read_csv(DATA_DIR / 'train.csv').set_index('ID').hardness
    best = {}
    for p in glob.glob(os.path.join(ROOT, 'experiments', '*', 'score.json')):
        name = os.path.basename(os.path.dirname(p))
        if not name.startswith(('cnn_', 'emb_', 'feat')) or not os.path.exists(os.path.join(os.path.dirname(p), 'oof.csv')):
            continue
        fam = 'fam_cnn' if name.startswith('cnn_') else 'fam_emb' if name.startswith('emb_') else 'fam_feat'
        cv = json.load(open(p))['cv_rmse']
        if fam not in best or cv < best[fam][1]:
            best[fam] = (name, cv)
    fams, cols, keys = ['fam_feat', 'fam_emb', 'fam_cnn'], [C_CLEAN, C_MID, C_G1], ['clean', 'mid', 'g1']
    fig, a = plt.subplots(figsize=(8.6, 4.0))
    for k, (f, c) in enumerate(zip(fams, cols)):
        o = pd.read_csv(os.path.join(ROOT, 'experiments', best[f][0], 'oof.csv')).set_index('ID').hardness
        e2 = (o - y.reindex(o.index)) ** 2
        v = [float(np.sqrt(e2[g.reindex(e2.index) == q].mean())) for q in keys]
        x = np.arange(3) + (k - 1) * 0.26
        a.bar(x, v, 0.24, color=c, label=t(f))
        for xi, vi in zip(x, v):
            a.text(xi, vi + 0.15, f'{vi:.1f}', ha='center', va='bottom', fontsize=8.6, color=INK)
    a.set_xticks(range(3)), a.set_xticklabels([f"{t(q)}\n(n = {(g == q).sum()})" for q in keys], fontsize=10, color=INK)
    a.set_ylabel(t('ge_y'), fontsize=10, color=INK)
    a.set_title(t('ge_title'), fontsize=12, fontweight='bold', color=INK)
    a.legend(frameon=False, fontsize=9.3, loc='upper left')
    tidy(a)
    a.set_ylim(0, a.get_ylim()[1] * 1.12)
    fig.tight_layout()
    save(fig, 'group_error.png')


def main():
    global LANG, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--lang', choices=('ko', 'en'), default='ko')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--fonts', nargs='*', default=[])
    ap.add_argument('--restored', help='folder of src.restore outputs for train images (data_restored/train)')
    ap.add_argument('--reader', action='append', default=[], help='NAME=path/to/het_cnn_train.parquet (repeatable)')
    ap.add_argument('--logs', help='folder of the laptop training logs')
    ap.add_argument('--only', nargs='*')
    args = ap.parse_args()
    LANG, OUT = args.lang, args.out
    for f in args.fonts:
        font_manager.fontManager.addfont(f)
    if args.fonts:
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=args.fonts[0]).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    os.makedirs(OUT, exist_ok=True)
    jobs = [('quality', fig_quality), ('segmentation', fig_segmentation), ('decomposition', fig_decomposition),
            ('ladder', fig_ladder), ('lb', fig_lb), ('cv_public', fig_cv_public), ('experiments', fig_experiments),
            ('group_error', fig_group_error)]
    if args.restored:
        jobs.append(('restore', lambda: fig_restore(args.restored)))
    if args.reader:
        jobs.append(('reader', lambda: fig_reader_heldout([r.split('=', 1) for r in args.reader])))
    if args.logs:
        jobs.append(('training', lambda: fig_training(args.logs)))
    for name, fn in jobs:
        if not args.only or name in args.only:
            fn()


if __name__ == '__main__':
    main()
