"""Second-level mass-univariate ERP inference using LIMO EEG.

Scientific purpose
------------------
Level 1 estimates the association between each linguistic predictor and
single-trial ERP amplitudes within each participant. Level 2 tests whether
those participant-level regression coefficients differ from zero at the
population level. Participants, rather than individual EEG trials, are the
observational units at this level.

For each linguistic predictor and ERP division, the official LIMO EEG
MATLAB toolbox aligns the participant coefficient maps, estimates the group
20% trimmed mean and its winsorized standard error, and performs a robust
two-sided one-sample test at every electrode and timepoint. LIMO constructs
a null distribution by centering and resampling participants with
replacement. Threshold-free cluster enhancement (TFCE) combines local
statistical strength with spatial and temporal support. The maximum TFCE
score from each null resample provides a reference distribution for
family-wise error control across the electrode-time map.

The Python script specifies the models, verifies the input alignment,
invokes the native LIMO functions and independently checks their statistical
outputs. Both the native TFCE p-values and conservative Monte Carlo
p-values are preserved. Correction across the 60 predictor-division maps
is an additional, explicitly selected Bonferroni option.

Each analysis uses a separate local working directory. After its statistics
have been validated and copied to the results directory, the full null
T/p and TFCE arrays are omitted from permanent storage by default. The
observed results, corrected maps, participant coefficients, resampling
indices, maximum null TFCE scores, settings and source checksums are
retained. Full null arrays can be retained with --retain-null-maps, for
example when other native LIMO correction procedures are required later.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import h5py
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

# Linguistic regressors in the first-level design, excluding the intercept.
PREDICTORS = (
    'human_cp', 'llm_cp', 'target_surprisal_bits', 'context_target_similarity',
    'target_zipf_frequency', 'target_n_letters', 'target_n_phonemes',
    'syntax_mean_dependency_distance', 'syntax_max_parse_depth',
    'syntax_n_subordinate_clauses', 'target_valence', 'target_arousal',
)
# The ERP divisions use their own participant sets and are tested separately.
ANALYSES = ('CP', 'GA', 'LD', 'Order', 'Time')
EXPECTED = {a: [f'sub-{i:02d}' for i in range(1, 25)
                if a == 'GA' or i not in (5, 10, 15, 18)] for a in ANALYSES}
# Common BioSemi electrode order and ERP sampling grid (512 Hz).
CHANNELS = [f'{g}{i}' for g in 'ABCD' for i in range(1, 33)]
TIMES = -201.171875 + np.arange(615) * (1000. / 512.)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def text_array(array):
    return ''.join(chr(int(c)) for c in np.asarray(array).ravel() if c)


def references(h, key, *, text=False):
    values = [h[r][()] for r in h[key][()].ravel()]
    return [text_array(a) for a in values] if text else np.array([float(a.item()) for a in values])


def check_model(directory, subject, analysis):
    """Verify that each beta map represents the intended first-level effect.

    Predictor order, estimation method, channel labels, electrode geometry,
    the time axis and the design rank must agree with the actual LIMO files.
    This prevents combining different predictors or misaligned observations.
    """
    where = f'{subject}/{analysis}'
    mpath = directory / 'model_manifest.json'
    bpath = directory / 'beta_manifest.tsv'
    lpath = directory / 'LIMO.mat'
    beta = directory / f'{subject}_desc-Betas.mat'
    for p in (mpath, bpath, lpath, beta):
        require(p.is_file() and p.stat().st_size > 0, f'{where}: missing/empty {p.name}')
    m = json.loads(mpath.read_text())
    require(m['predictors'] == list(PREDICTORS), f'{where}: predictor list')
    require(m['limo_method'] == 'WLS' and m['limo_zscore'] == 0, f'{where}: WLS/scaling mismatch')
    require(m['channel_names'] == CHANNELS and m['n_channels'] == 128, f'{where}: channel manifest')
    require(m['n_timepoints'] == 615 and m['time_start'] == TIMES[0] and m['time_end'] == TIMES[-1], f'{where}: time manifest')
    require(Path(m['design_matrix']).name == f'{subject}_erp-{analysis}_design_matrix.tsv', f'{where}: design identity')
    require(Path(m['erp_mat']).name == f'{subject}_task-N400Stimset_erp-{analysis}.mat', f'{where}: ERP identity')
    expected_terms = list(PREDICTORS) + ['constant']
    expected_types = ['continuous'] * 12 + ['constant']
    t = pd.read_csv(bpath, sep='\t').sort_values('beta_index')
    require(t['beta_index'].tolist() == list(range(1, 14)), f'{where}: beta indices')
    require(t['term'].tolist() == expected_terms and t['term_type'].tolist() == expected_types, f'{where}: beta term mapping')
    with h5py.File(lpath, 'r') as h:
        scalar = lambda key: float(h['LIMO/' + key][()].item())
        string = lambda key: text_array(h['LIMO/' + key][()])
        require(scalar('Level') == 1 and string('Analysis') == 'Time' and string('Type') == 'Channels', f'{where}: model type')
        require(string('design/status') == 'done' and string('design/method') == 'WLS', f'{where}: incomplete/wrong estimator')
        require(scalar('design/zscore') == 0 and scalar('design/nb_continuous') == 12, f'{where}: design options')
        require(references(h, 'LIMO/design/labels/description', text=True) == expected_terms, f'{where}: native LIMO labels')
        require(references(h, 'LIMO/data/chanlocs/labels', text=True) == CHANNELS, f'{where}: native channel labels')
        xyz = np.column_stack([references(h, 'LIMO/data/chanlocs/' + axis) for axis in 'XYZ'])
        require(xyz.shape == (128, 3) and np.isfinite(xyz).all() and len(np.unique(xyz, axis=0)) == 128, f'{where}: coordinates')
        times = h['LIMO/data/timevect'][()].ravel()
        require(np.array_equal(times, TIMES) and scalar('data/sampling_rate') == 512, f'{where}: native time axis')
        require(scalar('data/trim1') == 1 and scalar('data/trim2') == 615 and scalar('data/start') == TIMES[0] and scalar('data/end') == TIMES[-1], f'{where}: native time bounds')
        x = h['LIMO/design/X'][()]
        require(x.shape == (13, m['n_complete_rows']) and np.isfinite(x).all() and np.linalg.matrix_rank(x) == 13, f'{where}: design validity')
    with h5py.File(beta, 'r') as h:
        b = h['Betas'][()]
        require(b.shape == (13, 615, 128) and np.isfinite(b).all(), f'{where}: beta dimensions/finite values')
    return {'subject': subject, 'analysis': analysis, 'beta': str(beta.resolve()), 'limo': str(lpath.resolve()),
            'trials': int(m['n_complete_rows']), 'xyz': xyz,
            'sha256_beta': sha256(beta), 'sha256_limo': sha256(lpath),
            'sha256_manifest': sha256(mpath), 'sha256_beta_manifest': sha256(bpath)}


def preflight(root):
    """Verify the full participant inventory and common electrode montage."""
    expected = {(s, a) for a, subjects in EXPECTED.items() for s in subjects}
    actual = {(p.parent.parent.name, p.parent.name) for p in root.glob('sub-*/*/model_manifest.json')}
    require(actual == expected, f'Missing models: {sorted(expected - actual)}; unexpected: {sorted(actual - expected)}')
    records = {}; reference = None
    for a in ANALYSES:
        records[a] = []
        for s in EXPECTED[a]:
            r = check_model(root / s / a, s, a)
            if reference is None:
                reference = r['xyz']
            require(np.allclose(r.pop('xyz'), reference, rtol=0, atol=1e-10), f'{s}/{a}: montage coordinates differ')
            records[a].append(r)
        print(f'Preflight {a}: {len(records[a])} models passed', flush=True)
    return records


MATLAB_LAYOUT = r"""function checked_layout(limo_file, output_file, toolbox)
addpath(genpath(toolbox));
% Construct the common electrode neighbourhood from the recorded montage.
% TFCE uses these spatial neighbours and adjacent time samples.
S = load(limo_file,'LIMO');
expected_chanlocs = S.LIMO.data.chanlocs;
EEG = struct('chanlocs', expected_chanlocs, 'nbchan',128,'trials',1,'pnts',1, ...
    'srate',512,'xmin',0,'xmax',0,'data',zeros(128,1,1));
[~,channeighbstructmat] = limo_get_channeighbstructmat(EEG,0.37);
assert(isequal(size(channeighbstructmat),[128 128]),'Incorrect neighbour dimensions');
A = logical(channeighbstructmat); A(1:129:end) = false;
assert(isequal(A,A'),'Asymmetric neighbour graph');
assert(all(sum(A,2)>0),'Isolated electrode');
assert(numel(unique(conncomp(graph(A))))==1,'Disconnected neighbour graph');
save(output_file,'expected_chanlocs','channeighbstructmat','-v7.3');
end
"""

MATLAB_RUN = r"""function checked_group(beta_list_file,layout,beta_index,outdir,result_dir,toolbox,nboot,seed)
addpath(genpath(toolbox));
set(0,'DefaultFigureVisible','off');
% Set the random generator used to construct the participant resampling table.
rng(seed,'twister');
lines = strip(readlines(beta_list_file)); lines(lines=="")=[];
files = cellstr(lines);
cd(outdir);
% LIMO aligns the individual beta maps and invokes its robust group test.
% limo_random_robust estimates the 20% trimmed mean and the one-sample
% t statistic; its bootstrap procedure centers the subject coefficients
% under the null and resamples them with replacement.
% TFCE is applied to the observed and resampled statistical maps.
% The Python preflight checks design and coefficient identity before this call.
limo_random_select('one sample t-test',layout,'LIMOfiles',files, ...
    'analysis_type','Full scalp analysis','parameters',{double(beta_index)}, ...
    'type','Channels','nboot',double(nboot),'tfce',1,'skip design check','Yes');
cd(outdir);
name = sprintf('One_Sample_Ttest_parameter_%d.mat',beta_index);
assert(isfile(name) && isfile('LIMO.mat') && isfile('Yr.mat'),'Missing group outputs');
S = load('LIMO.mat','LIMO'); LIMO=S.LIMO;
assert(LIMO.Level==2 && strcmpi(LIMO.design.method,'Trimmed mean'),'Wrong group method');
assert(LIMO.design.bootstrap==nboot && LIMO.design.tfce==1,'Missing bootstrap or TFCE');
assert(LIMO.data.sampling_rate==512 && LIMO.data.start==-201.171875 && LIMO.data.end==998.046875,'Wrong group time axis');
assert(isequal({LIMO.data.expected_chanlocs.labels},{LIMO.data.chanlocs.labels}),'Group channel mismatch');
% Compute native TFCE-corrected p-values and significance masks using
% the maximum statistic over the full electrode-time map under H0.
[M,mask,mytitle] = limo_stat_values(name,0.05,3,LIMO);
assert(isequal(size(M),[128 615]) && isequal(size(mask),[128 615]),'TFCE correction failed');
assert(all(isfinite(M(:))) && all(M(:)>=0 & M(:)<=1),'Invalid native corrected p-values');
save('native_tfce_correction.mat','M','mask','mytitle','-v7.3');
% Store the permanent results location in the LIMO configuration after
% all native calculations are complete. The input beta paths are unchanged.
LIMO.dir = result_dir;
save(fullfile(outdir,'LIMO.mat'),'LIMO');
close all force;
end
"""


def mq(value):
    return "'" + str(value).replace("'", "''") + "'"


def run_matlab(executable, helpers, command):
    subprocess.run([executable, '-licmode', 'onlinelicensing', '-batch',
                    f'addpath({mq(helpers)}); {command}'], check=True)


def read_map(file, key, shape):
    with h5py.File(file, 'r') as h:
        a = h[key][()]
    require(a.shape == shape and np.isfinite(a).all(), f'{file.name}: invalid shape/values {a.shape}')
    return a


def validate_group(out, records, index, nboot, family):
    """Verify native LIMO statistics and save the final group inference maps.

    The group input is compared with the original participant beta maps.
    The trimmed-mean test and the TFCE maximum-statistic correction are
    independently checked using the native outputs. Complete null arrays
    are read in batches to limit Python memory use.
    """
    name = f'One_Sample_Ttest_parameter_{index}'
    n = len(records)
    yr = read_map(out / 'Yr.mat', 'Yr', (n, 615, 128))

    # Check the exact set of participant coefficient maps, regardless of order.
    hashes = [hashlib.sha256(np.ascontiguousarray(x, dtype='<f8').tobytes()).hexdigest() for x in yr]
    expected_hashes = []
    for record in records:
        require(sha256(record['beta']) == record['sha256_beta'], 'First-level beta changed after preflight')
        require(sha256(record['limo']) == record['sha256_limo'], 'First-level LIMO config changed after preflight')
        with h5py.File(record['beta'], 'r') as h:
            v = h['Betas'][index-1]
        expected_hashes.append(hashlib.sha256(np.ascontiguousarray(v, dtype='<f8').tobytes()).hexdigest())
    require(sorted(hashes) == sorted(expected_hashes), 'LIMO Yr differs from requested subject beta maps')
    stats = read_map(out / (name+'.mat'), 'one_sample', (5, 615, 128))
    # At each electrode-time point, trim floor(0.2*n) observations from
    # each tail. Use the winsorized variance and the degrees of freedom
    # of the trimmed sample, following the native limo_trimci formula.
    g = math.floor(.2*n); k = n-2*g
    ordered = np.sort(yr, axis=0)
    mean = ordered[g:n-g].mean(axis=0)
    wins = ordered.copy(); wins[:g] = ordered[g]; wins[n-g:] = ordered[n-g-1]
    se = wins.std(axis=0, ddof=1) / (0.6 * np.sqrt(n))  # Winsorized standard error.
    require(np.all(se>0), 'Zero robust standard error')
    t = mean/se; p = 2*student_t.sf(np.abs(t),k-1)
    for i, value in enumerate((mean,se,np.full(mean.shape,k-1),t,p)):
        require(np.allclose(stats[i],value,rtol=1e-9,atol=1e-10), f'Native statistic {i} differs from independent trimmed test')
    observed = read_map(out/'tfce'/(name+'_desc-tfce.mat'),'tfce_score',(615,128))

    # Validate the complete null T/p arrays before reducing storage.
    null_file = out/'H0'/(name+'_desc-H0.mat')
    with h5py.File(null_file,'r') as h:
        d = h['H0_one_sample']; require(d.shape==(nboot,2,615,128),'Wrong bootstrap shape')
        for i in range(0,nboot,16):
            a=d[i:i+16]; require(np.isfinite(a).all() and (a[:,1]>=0).all() and (a[:,1]<=1).all(),'Invalid null T/p maps')
    # For map-wise TFCE inference only the maximum score from each null
    # resample is required. Keep these maxima in bootstrap iteration order.
    null_tfce = out/'H0'/(name+'_desc-tfceH0.mat')
    maxima=[]
    with h5py.File(null_tfce,'r') as h:
        d=h['tfce_H0_score']; require(d.shape==(nboot,615,128),'Wrong TFCE null shape')
        for i in range(0,nboot,16):
            a=d[i:i+16]; require(np.isfinite(a).all(),'Invalid TFCE null values')
            maxima.extend(np.max(np.abs(a),axis=(1,2)).tolist())
    # Maximum-TFCE Monte Carlo p-values with inclusive ties and a plus-one adjustment.
    maxima=np.array(maxima); count=nboot-np.searchsorted(np.sort(maxima),np.abs(observed),side='left')
    corrected=(count+1)/(nboot+1)
    native = read_map(out/'native_tfce_correction.mat','M',(615,128))
    require((native>=0).all() and (native<=1).all(),'Invalid native corrected p map')
    require((observed>=0).all() and (maxima>=0).all(),'Unexpected signed TFCE convention')
    native_expected=np.maximum(1/nboot, 1-np.searchsorted(np.sort(maxima),observed,side='right')/nboot)
    require(np.allclose(native,native_expected,atol=1e-12,rtol=0),'Native TFCE p-values differ from native max-correction formula')
    # The TFCE correction controls the family of electrode-time tests
    # within one map. If the inferential family is all 60 maps, apply an
    # additional Bonferroni adjustment to the within-map corrected p-values.
    final = corrected if family=='map' else np.minimum(1.,60*corrected)
    # Save the effect estimates, test statistics and corrected p-values.
    from scipy.io import savemat
    savemat(out/'checked_group_statistics.mat', {'trimmed_mean':mean.T,'standard_error':se.T,
            'df':k-1,'t':t.T,'p_uncorrected':p.T,'p_tfce_within_map':corrected.T,
            'p_selected_family':final.T,'significant_mask':(final<=.05).T,
            'null_max_abs_tfce':maxima,'times_ms':TIMES,'channel_labels':np.array(CHANNELS,dtype=object)})
    return {'n_subjects':n,'df':k-1,'nboot':nboot,'correction':family,
            'native_p_min':float(native.min()),'within_map_p_min':float(corrected.min()),
            'selected_family_p_min':float(final.min()),'n_significant_points':int((final<=.05).sum())}


def estimate_work_bytes(n_subjects, nboot):
    """Approximate uncompressed output arrays for one LIMO analysis.

    Each bootstrap produces a T map, a p map and a TFCE map. The estimate
    also includes the resampling-index table, participant maps and final
    statistical maps. It is a disk estimate, not a MATLAB RAM requirement.
    """
    n_channels, n_times = len(CHANNELS), len(TIMES)
    map_bytes = n_channels * n_times * 8
    boot_table_bytes = n_channels * n_subjects * nboot * 8
    return map_bytes * (3 * nboot + n_subjects + 20) + boot_table_bytes


def null_map_paths(beta_index):
    """Identify the two full native bootstrap arrays for this parameter."""
    name = f'One_Sample_Ttest_parameter_{beta_index}'
    return {
        Path('H0') / f'{name}_desc-H0.mat',
        Path('H0') / f'{name}_desc-tfceH0.mat',
    }


def publish_validated_results(work, target, beta_index, retain_null_maps):
    """Copy the validated scientific outputs before releasing local storage.

    The full bootstrap arrays are needed for native correction and checking,
    but not for the already calculated TFCE p-values. Preserve the native
    observed maps and bootstrap index table, the group input and all final
    statistics. Record the omitted files and verify every retained copy.
    A complete results directory is published only after verification.
    """
    name = f'One_Sample_Ttest_parameter_{beta_index}'
    null_paths = null_map_paths(beta_index)
    required = {
        Path('LIMO.mat'), Path('Yr.mat'),
        Path(f'{name}.mat'),
        Path('tfce') / f'{name}_desc-tfce.mat',
        Path('H0') / 'boot_table.mat',
        Path('native_tfce_correction.mat'),
        Path('checked_group_statistics.mat'),
        Path('subject_beta_files.txt'), Path('run_config.json'),
        Path('validated.json'),
    } | null_paths
    for rel in required:
        file = work / rel
        require(file.is_file() and file.stat().st_size > 0,
                f'Missing scientific output: {rel}')

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(target.name + '__incomplete')
    require(not target.exists() and not staging.exists(),
            f'Results directory already exists: {target}')
    staging.mkdir()
    copied, omitted = {}, {}
    for source in sorted(work.rglob('*')):
        if not source.is_file():
            continue
        rel = source.relative_to(work)
        if rel in null_paths and not retain_null_maps:
            omitted[rel.as_posix()] = source.stat().st_size
            continue
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        digest = sha256(source)
        require(dest.stat().st_size == source.stat().st_size
                and sha256(dest) == digest, f'Result copy verification failed: {rel}')
        copied[rel.as_posix()] = {'bytes': dest.stat().st_size, 'sha256': digest}

    # The resampling table and null maxima allow the statistical inference
    # to be reproduced without retaining all spatial-temporal null arrays.
    manifest = {
        'full_null_maps_retained': retain_null_maps,
        'retained_files': copied,
        'omitted_null_files_bytes': omitted,
        'retained_bytes': sum(f['bytes'] for f in copied.values()),
        'omitted_bytes': sum(omitted.values()),
        'tfce_results': 'checked_group_statistics.mat',
        'native_tfce_results': 'native_tfce_correction.mat',
    }
    (staging / 'storage_manifest.json').write_text(json.dumps(manifest, indent=2))
    require(json.loads((staging / 'storage_manifest.json').read_text()) == manifest,
            'Storage manifest verification failed')
    staging.rename(target)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first-level-dir',type=Path,required=True)
    p.add_argument('--limo-tools',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True,
                   help='Path to a new permanent group-results directory')
    p.add_argument('--work-dir',type=Path,
                   default=Path('/content') if Path('/content').is_dir() else Path(tempfile.gettempdir()),
                   help='Local volume for one analysis and its temporary bootstrap arrays')
    p.add_argument('--retain-null-maps',action='store_true',
                   help='Also keep the complete native bootstrap T/p and TFCE arrays')
    p.add_argument('--matlab-command',default='/usr/local/MATLAB/R2025a/bin/matlab')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true'); mode.add_argument('--pilot',action='store_true'); mode.add_argument('--all',action='store_true')
    p.add_argument('--analysis',choices=ANALYSES,default='CP'); p.add_argument('--predictor',choices=PREDICTORS,default='human_cp')
    p.add_argument('--nboot',type=int,default=100)
    p.add_argument('--family',choices=['map','all60'],help='Required for production; map is exploratory across maps; all60 is Bonferroni across 60 TFCE maps')
    p.add_argument('--seed',type=int,default=20261204)
    args=p.parse_args()
    root=args.first_level_dir.resolve(); out=args.output_dir.resolve(); toolbox=args.limo_tools.resolve()
    require(root.is_dir(), 'First-level directory does not exist')
    require(not out.exists() and root not in out.parents and out not in root.parents, 'Output must be a new, separate directory outside Level 1')
    require(0<=args.seed<2**32-60,'Seed outside valid range')
    require(args.nboot>=20,'At least 20 bootstraps needed for a pilot')
    if args.all:
        require(args.family is not None,'Choose a statistical family before the production run')
        require(args.nboot>=1000,'Production requires at least 1000 bootstraps')
        if args.family=='all60': require(args.nboot>=1199,'At least 1199 bootstraps needed for 60-map Bonferroni resolution; more recommended')
    family=args.family or 'map'
    records=preflight(root)
    out.mkdir(parents=True,exist_ok=False)
    report={'models':records,'n_models':sum(map(len,records.values())),'status':'preflight_passed'}
    (out/'preflight.json').write_text(json.dumps(report,indent=2))
    if args.preflight_only:
        print('104-model preflight passed; no group statistics run.'); return
    for f in ('limo_random_select.m','limo_random_robust.m','limo_stat_values.m','limo_tfce_handling.m','limo_get_channeighbstructmat.m'):
        require((toolbox/f).is_file(),f'Missing native LIMO file {f}')
    executable=shutil.which(args.matlab_command)
    require(executable is not None,'MATLAB executable not found. Specify its path with --matlab-command.')
    helpers=out/'helpers'; helpers.mkdir()
    (helpers/'checked_layout.m').write_text(MATLAB_LAYOUT); (helpers/'checked_group.m').write_text(MATLAB_RUN)
    layout=out/'expected_chanlocs.mat'
    run_matlab(executable,helpers,f'checked_layout({mq(records["CP"][0]["limo"])},{mq(layout)},{mq(toolbox)});')
    source_hashes={str(f.relative_to(toolbox)):sha256(f) for f in toolbox.rglob('*.m')}
    jobs=[(a,pr) for a in ANALYSES for pr in PREDICTORS] if args.all else [(args.analysis,args.predictor)]
    # Use a separate local working directory for each predictor-division
    # pair so bootstrap arrays from multiple analyses do not accumulate.
    work_root = args.work_dir.expanduser().resolve()
    require(work_root != root and root not in work_root.parents,
            'Working directory must not be inside Level 1 results')
    require(work_root != out and out not in work_root.parents,
            'Working directory must not be inside permanent results')
    work_root.mkdir(parents=True, exist_ok=True)
    largest = max(estimate_work_bytes(len(records[a]), args.nboot) for a, _ in jobs)
    print(f'Running {len(jobs)} maps sequentially with {args.nboot} bootstraps. '
          f'Approximate uncompressed local output per map: up to {largest/1e9:.2f} GB. '
          f'Full null arrays retained: {args.retain_null_maps}.', flush=True)

    for a, pr in jobs:
        index = PREDICTORS.index(pr) + 1
        seed = args.seed + ANALYSES.index(a) * 12 + index - 1
        target = out / a / pr
        needed = estimate_work_bytes(len(records[a]), args.nboot)
        if shutil.disk_usage(work_root).free < needed + 256 * 1024**2:
            raise RuntimeError('Insufficient local disk space for one analysis. '
                               'Choose a larger local --work-dir.')
        work = Path(tempfile.mkdtemp(prefix=f'limo_{a}_{index:02d}_', dir=work_root))
        print(f'{a}/{pr}: local working directory {work}', flush=True)
        try:
            beta_list = work / 'subject_beta_files.txt'
            beta_list.write_text('\n'.join(r['beta'] for r in records[a]) + '\n')
            config = {
                'analysis': a, 'predictor': pr, 'beta_index': index,
                'subjects': EXPECTED[a], 'seed': seed, 'nboot': args.nboot,
                'family': family, 'mode': 'pilot' if args.pilot else 'production',
                'limo_source_sha256': source_hashes,
                'retain_null_maps': args.retain_null_maps,
            }
            (work / 'run_config.json').write_text(json.dumps(config, indent=2))

            # LIMO produces the complete native group and bootstrap outputs
            # locally, using the same statistical functions for every map.
            run_matlab(executable, helpers,
                       f'checked_group({mq(beta_list)},{mq(layout)},{index},'
                       f'{mq(work)},{mq(target)},{mq(toolbox)},{args.nboot},{seed});')
            summary = validate_group(work, records[a], index, args.nboot, family)
            (work / 'validated.json').write_text(json.dumps(summary, indent=2))

            # Final maps and reproducibility information are copied and
            # verified before the temporary native arrays are removed.
            storage = publish_validated_results(work, target, index, args.retain_null_maps)
        except BaseException:
            print(f'{a}/{pr}: analysis or result transfer did not complete. '
                  f'Local files remain in {work}.', flush=True)
            raise
        shutil.rmtree(work)
        print(f'{a}/{pr}: validated and saved; '
              f'{storage["retained_bytes"]/1e6:.1f} MB retained, '
              f'{storage["omitted_bytes"]/1e9:.2f} GB of null arrays omitted.', flush=True)
        print(a, pr, summary, flush=True)
    (out/'complete.json').write_text(json.dumps({'maps_validated':len(jobs),'mode':'pilot' if args.pilot else 'production', 'full_null_maps_retained': args.retain_null_maps},indent=2))


if __name__=='__main__': main()
