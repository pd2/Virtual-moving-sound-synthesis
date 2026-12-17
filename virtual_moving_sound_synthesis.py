#!/usr/bin/env python3
"""Virtual moving sound synthesis using the Wisconsin HRTF database.

Python port of ``virtual_moving_sound_synthesis_wisc_v7p8.m``.

This module synthesizes stereo audio signals that simulate moving sound
sources for a specified angular speed and path at a given resolution.
It first extracts the HRIR from the Wisconsin HRTF database, computes the
equalization required for diffuse field response, interpolates linearly in
the frequency domain for the positions requested, resamples to the output
sampling rate required, convolves with the input of the user's choice and
applies equalization together with a global scale factor, then concatenates
the responses to simulate movement in the virtual soundscape and finally
saves the output as a wav file.

Usage
-----
From the command line::

    python virtual_moving_sound_synthesis.py --subj 1 --speed 100 --res 1 \
        --trajectory 1 2 3 4 --input Vintro.wav

From Python::

    from virtual_moving_sound_synthesis import synthesize
    out_file, out_sig, fs = synthesize(subj_no=1, speed=100, angular_res=1)

Author: Pradeep Dheerendra, Auditory Cognition Group,
Institute of Neuroscience, Newcastle University, NCL, UK
(C) 2015. Python port 2026. Released under the GNU GPL v3 (see LICENSE.txt).
"""

import argparse
import os
from fractions import Fraction

import numpy as np
from scipy import signal
from scipy.io import wavfile

__version__ = "7.8"

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Database parameters (Wisconsin HRTF database) - do not modify
# ---------------------------------------------------------------------------
FS_DB = 50e3                      # database sampling frequency in Hz
N_CH = 2                          # stereo
SUBJ_LIST = ["afw", "sjx", "sos", "sou", "sow"]

FIRST_ELE, LAST_ELE, JUMP_ELE = -50, 80, 10     # elevation angles (deg)
FIRST_AZI, LAST_AZI, JUMP_AZI = -170, 180, 10   # azimuth angles (deg)
ELE_LIST = np.arange(FIRST_ELE, LAST_ELE + 1, JUMP_ELE)
AZI_LIST = np.arange(FIRST_AZI, LAST_AZI + 1, JUMP_AZI)
TOT_ELE = len(ELE_LIST)
TOT_AZI = len(AZI_LIST)

# zenith - 90 degrees (directly overhead) is not listed in the above arrays
OFFSET = 1

# total number of positions in the dataset
N_HRIR = TOT_AZI * TOT_ELE + OFFSET


def get_db_indx(az, el):
    """Convert azimuth and elevation (deg) into a 0-based database column."""
    return int(round(((190 - az) / 10 - 1) * TOT_ELE + (90 - el) / 10 + OFFSET)) - 1


def conv_to_db_angle(ang):
    """Wrap an angle into the (-179, 180] range used by the database."""
    return np.mod(ang + 179, 360) - 179


# ---------------------------------------------------------------------------
# MATLAB-compatible helpers
# ---------------------------------------------------------------------------
def matlab_colon(start, step, stop):
    """Equivalent of MATLAB's ``start:step:stop`` (endpoint inclusive)."""
    if step == 0 or (stop - start) * step < 0:
        return np.array([])
    n = int(np.floor((stop - start) / step + 1e-10))
    return start + np.arange(n + 1) * step


def matlab_resample(x, p, q, n=10, beta=5.0):
    """Equivalent of MATLAB's ``resample(x, p, q)`` applied along axis 0.

    Uses the same Kaiser-windowed least-squares FIR design and delay
    compensation as MATLAB so that results match closely.
    """
    frac = Fraction(int(p), int(q)).limit_denominator()
    p, q = frac.numerator, frac.denominator
    if p == 1 and q == 1:
        return np.array(x, copy=True)

    pqmax = max(p, q)
    fc = 1 / 2 / pqmax
    L = 2 * n * pqmax + 1
    h = signal.firls(L, [0, 2 * fc, 2 * fc, 1], [1, 1, 0, 0]) * np.kaiser(L, beta)
    h = p * h / np.sum(h)

    Lhalf = (L - 1) / 2
    Lx = x.shape[0]
    nz = int(np.floor(q - np.mod(Lhalf, q)))
    h = np.concatenate([np.zeros(nz), h])
    Lhalf = Lhalf + nz
    delay = int(np.floor(np.ceil(Lhalf) / q))
    nz1 = 0
    while np.ceil(((Lx - 1) * p + len(h) + nz1) / q) - delay < np.ceil(Lx * p / q):
        nz1 += 1
    h = np.concatenate([h, np.zeros(nz1)])

    y = signal.upfirdn(h, x, p, q, axis=0)
    Ly = int(np.ceil(Lx * p / q))
    return y[delay:delay + Ly]


def audioread(path):
    """Read a wav file as float64 in [-1, 1] (like MATLAB's audioread)."""
    fs, data = wavfile.read(path)
    if data.dtype == np.uint8:
        data = (data.astype(np.float64) - 128) / 128
    elif np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / (-float(np.iinfo(data.dtype).min))
    else:
        data = data.astype(np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    return data, fs


def audiowrite(path, data, fs):
    """Write float data as 16-bit PCM wav (like MATLAB's audiowrite)."""
    data = np.clip(np.asarray(data, dtype=np.float64), -1.0, 1.0)
    # MATLAB scales by 2^15 and floors, clipping +1.0 to 32767
    pcm = np.clip(np.floor(data * 32768), -32768, 32767).astype(np.int16)
    wavfile.write(path, int(fs), pcm)


def _fmt_num(x):
    """Format a number like MATLAB's num2str."""
    return "{:.5g}".format(x)


# ---------------------------------------------------------------------------
# Main synthesis
# ---------------------------------------------------------------------------
def synthesize(
    db_path=os.path.join(HERE, "dataset"),
    inp_path=os.path.join(HERE, "input"),
    out_path=os.path.join(HERE, "output"),
    subj_no=1,
    speed=100,
    angular_res=1,
    trajectory_list=(1, 2, 3, 4),
    inp_file="Vintro.wav",
    op_filename_prefix="moving_sound_subj_",
    tot_duration=4.9,
    azi_L_extreme_pos=-80,
    azi_R_extreme_pos=80,
    elevation=0,
    domain="freq",
    method="linear",
    f_min=300,
    f_max=8000,
    blk_dur=10e-3,
    flag_enable_xfade=False,
    flag_sigmoid_trans=False,
    blk_dur_sgmd=1e-3,
    n_ch_out=2,
    file_extn=".wav",
    flag_debug=False,
    tmp_path="tmp",
    verbose=3,
):
    """Synthesize a moving sound stimulus and save it as a wav file.

    Parameters
    ----------
    db_path : str
        Path to the HRTF datasets (``afw.mat`` ... ``sow.mat``).
    inp_path : str
        Path to the folder containing the input file.
    out_path : str
        Path to store the output files.
    subj_no : int
        Wisconsin subject number from 1 to 5; 0 for the average of subjects.
    speed : float
        Speed at which to move the sound source in degrees per second.
    angular_res : float
        Angular resolution of the movement in degrees.
    trajectory_list : sequence of int
        Auditory object trajectory; make a closed loop to avoid sudden jumps.
        1: Left to Center, 2: Center to Right, 3: Right to Center,
        4: Center to Left.
    inp_file : str
        Mono wav file to obtain the response for.
    op_filename_prefix : str
        Prefix for the output file names.
    tot_duration : float
        Total duration of the movement in seconds.
    azi_L_extreme_pos, azi_R_extreme_pos : float
        Extreme azimuth positions (deg) in the left / right hemifields.
        0 is straight ahead, +ve azimuths to the right, -ve to the left.
    elevation : float
        Fixed elevation (deg) at which the sound moves. 0 is the horizontal
        plane at ear level, +ve above and -ve below this plane.
    domain : {'freq', 'time'}
        Domain of HRIR interpolation.
    method : str
        Interpolation method (only 'linear' is supported).
    f_min, f_max : float
        Frequency range (Hz) for diffuse-field equalization.
    blk_dur : float
        Duration (s) of each block for block processing of the output.
    flag_enable_xfade : bool
        Enable cross fade upon filter update.
    flag_sigmoid_trans : bool
        Enable sigmoid transition at lower resolutions.
    blk_dur_sgmd : float
        Block duration (s) used during sigmoid transition.
    n_ch_out : int
        2 for regular output; 1 for spectrotemporal control.
    file_extn : str
        File extension for the output files.
    flag_debug : bool
        Enable debug output (writes each block to ``tmp_path``).
    tmp_path : str
        Path to output debug / tmp data.
    verbose : int
        Amount of info printed: 0 silent, 1 minimal, 2 all, 3 debug info.
        Error messages are not affected by this setting.

    Returns
    -------
    out_file_name : str
        Path of the saved wav file.
    out_sig : ndarray, shape (n_samples, n_ch_out)
        Synthesized output signal.
    fs : int
        Sampling frequency of the output.
    """
    if method != "linear":
        raise ValueError("Unsupported: method of interpolation '%s'" % method)
    if domain not in ("freq", "time"):
        raise ValueError("Unsupported: Domain of interpolation '%s'" % domain)

    # ---------------- initializations ----------------
    if not 0 <= subj_no <= 5:
        raise ValueError("Error subj_no: out of range. select 1-5 (0 for avg)")

    n_ch_out = min(n_ch_out, N_CH)
    if flag_debug:
        verbose = 3
    trajectory_list = list(trajectory_list)

    if verbose >= 1:
        print("Computing parameters")

    # ---------------- loading of data: database HRIR & input signal --------
    if verbose >= 2:
        print("HRTF database")

    if not os.path.isdir(db_path):
        raise FileNotFoundError("Error: Database path does not exist: %s" % db_path)

    def load_subject(name):
        file = os.path.join(db_path, name + ".mat")
        if not os.path.isfile(file):
            raise FileNotFoundError("Error: HRTF DB file does not exist: %s" % file)
        from scipy.io import loadmat
        d = loadmat(file)
        return d["hrtf_l"].astype(np.float64), d["hrtf_r"].astype(np.float64)

    if subj_no == 0:
        # compute the mean of the HRTFs to obtain dataset average
        subj_name = "avg"
        hrtf_l = hrtf_r = 0
        for name in SUBJ_LIST:
            l, r = load_subject(name)
            hrtf_l = hrtf_l + l
            hrtf_r = hrtf_r + r
        hrtf_l = hrtf_l / len(SUBJ_LIST)
        hrtf_r = hrtf_r / len(SUBJ_LIST)
    else:
        subj_name = SUBJ_LIST[subj_no - 1]
        hrtf_l, hrtf_r = load_subject(subj_name)

    # loading input signal
    if not os.path.isdir(inp_path):
        raise FileNotFoundError("Error: Input path does not exist: %s" % inp_path)
    file = os.path.join(inp_path, inp_file)
    if not os.path.isfile(file):
        raise FileNotFoundError("Error: Input file does not exist: %s" % file)
    inp_signal, fs_inp = audioread(file)
    if inp_signal.shape[1] != 1:
        raise ValueError("Unsupported: input file must be mono, got %d channels"
                         % inp_signal.shape[1])
    inp_signal = inp_signal[:, 0]
    len_sig = len(inp_signal)

    # ---------------- resampling of HRTF to match output fs ----------------
    # output sampling frequency is same as input signal sampling frequency
    fs = fs_inp

    if fs_inp != FS_DB:
        if verbose >= 2:
            print("Resampling HRTF database")
        hrtf_l = matlab_resample(hrtf_l, fs_inp, FS_DB)
        hrtf_r = matlab_resample(hrtf_r, fs_inp, FS_DB)

    # length of the impulse response
    len_hn = hrtf_r.shape[0]

    # hrir_db[sample, position, channel]
    hrir_db = np.stack([hrtf_l, hrtf_r], axis=2)
    del hrtf_l, hrtf_r

    # ---------------- chunk selection parameters ----------------
    if verbose >= 2:
        print("audio segment")

    # total angular distance of the ideal output file at specified speed
    ang_dist = tot_duration * speed  # degrees
    # number of chunks needed to generate output - 1 chunk per position
    num_chunks = int(round(ang_dist / angular_res))
    # duration (per chunk of data) extracted per spatial position
    dur_per_chunk = tot_duration / num_chunks  # sec
    # chunk size in samples
    orig_chunk_size = int(np.ceil(dur_per_chunk * fs))
    # output speed & duration
    out_speed = ang_dist / (num_chunks * orig_chunk_size / fs)
    out_duration = ang_dist / out_speed

    # ---------------- trajectory computation ----------------
    if verbose >= 2:
        print("trajectory path")

    # minimum angular resolution supported at this specified speed
    min_ang_res = speed / fs  # degrees

    # start and stop azimuth positions of each trajectory supported here
    trajectory_azi = np.array([
        [azi_L_extreme_pos, 0 - min_ang_res],   # trajectory 1
        [0, azi_R_extreme_pos - min_ang_res],   # trajectory 2
        [azi_R_extreme_pos, 0 + min_ang_res],   # trajectory 3
        [0, azi_L_extreme_pos + min_ang_res],   # trajectory 4
    ])

    # angular distance on each trajectory
    dists = np.abs(np.diff(trajectory_azi, axis=1)).ravel()
    if not np.allclose(dists, dists[0]):
        raise ValueError("Unsupported: Angular distance covered in each "
                         "trajectory has to be identical")
    shuttle_dis = np.mean(dists)

    num_trajectory = len(trajectory_list)
    # number of shuttles to take to complete the total duration
    num_shuttles = int(np.ceil(ang_dist / np.ceil(shuttle_dis)))

    segments = []
    for k in range(num_shuttles):
        # circular addressing
        shuttle = trajectory_list[k % num_trajectory]
        start_azi, stop_azi = trajectory_azi[shuttle - 1]
        jump = angular_res * np.sign(stop_azi - start_azi)
        segments.append(matlab_colon(start_azi, jump, stop_azi))
    arr_azi = np.concatenate(segments)

    # truncate to computed number of chunks
    arr_azi = arr_azi[:num_chunks]

    # ------- sigmoid transition of angular position at lower resolution -----
    if flag_sigmoid_trans and angular_res > 1:
        # override the settings to disable cross fade
        flag_enable_xfade = False

        # angular resolution during sigmoid transition
        ang_res_sigmoid = 1
        # fix the chunk size to requested block size during sigmoid transition
        min_chunk_size = int(np.ceil(blk_dur_sgmd * fs))
        # number of blocks at each angular position
        blocks_per_chunk = int(round(orig_chunk_size / min_chunk_size))
        # number of blocks to be used for sigmoid transition
        blks_per_trans = int(np.ceil(angular_res / ang_res_sigmoid))
        # length of the repetition for the "pre-part" and "post-part"
        pre_rep_no = int(np.floor((blocks_per_chunk - blks_per_trans) / 2))
        post_rep_no = int(np.ceil((blocks_per_chunk - blks_per_trans) / 2))

        # pre-part of first chunk separately as it does not have transition
        parts = [np.repeat(arr_azi[0], int(np.floor(blocks_per_chunk / 2)))]
        for k in range(num_chunks - 1):
            start_azi = arr_azi[k]
            stop_azi = arr_azi[k + 1]
            jump = ang_res_sigmoid * np.sign(stop_azi - start_azi)
            # fixed pre-position, sigmoid transition, fixed post-position
            parts.append(np.repeat(start_azi, max(pre_rep_no, 0)))
            parts.append(matlab_colon(start_azi, jump, stop_azi - jump))
            parts.append(np.repeat(stop_azi, max(post_rep_no, 0)))
        # post-part of last chunk separately as it does not have transition
        parts.append(np.repeat(arr_azi[num_chunks - 1],
                               int(np.ceil(blocks_per_chunk / 2))))
        array_azi = np.concatenate(parts)

        blk_dur = blk_dur_sgmd
        chunk_size = min_chunk_size
    else:
        # also covers high angular resolution (<= 1 deg) where it is not needed
        array_azi = arr_azi
        chunk_size = orig_chunk_size

    # number of spatial positions to concatenate the response
    num_azi = len(array_azi)

    # ---------------- diffuse field response computation ----------------
    if verbose >= 2:
        print("Diffuse Field Response")

    # indices corresponding to limits of the spectrum for equalization
    ind_fmin = int(np.ceil(f_min / fs * len_hn))  # 1-based, as in MATLAB
    ind_fmax = int(np.ceil(f_max / fs * len_hn))

    N_FFT = int(2 ** np.ceil(np.log2(len_hn)))

    dif_fld_eq = np.zeros((N_FFT, N_CH))
    for ch in range(N_CH):
        # initiate with zenith HRTF magnitude
        h_n = hrir_db[:, get_db_indx(180, 90), ch]
        dfr = np.abs(np.fft.fft(h_n, N_FFT)) ** 2

        # iterate over every elevation and azimuth angle
        for ele in ELE_LIST:
            for azi in AZI_LIST:
                h_n = hrir_db[:, get_db_indx(azi, ele), ch]
                dfr = dfr + np.abs(np.fft.fft(h_n, N_FFT)) ** 2

        # RMS computation for diffuse field response
        df_res = np.sqrt(dfr / N_HRIR)

        # max gain required within the audible range
        max_gain_lim = 1 / np.min(df_res[ind_fmin - 1:ind_fmax])

        # gain limit the equalization filter
        dif_fld_eq[:, ch] = np.minimum(max_gain_lim, 1 / df_res)

    # ---------------- HRIR interpolation ----------------
    if verbose >= 2:
        print("HRIR interpolation")

    uniq_azi_arr = np.unique(array_azi)
    num_uniq_azi = len(uniq_azi_arr)
    hrir = np.zeros((len_hn, num_uniq_azi, N_CH))

    for k, azi in enumerate(uniq_azi_arr):
        if np.any(AZI_LIST == azi):
            # azimuth is part of the database: data extraction
            hrir[:, k, :] = hrir_db[:, get_db_indx(azi, elevation), :]
            continue

        # interpolation of HRTFs between neighbouring database positions
        azi_a = np.floor(azi / 10) * 10
        azi_b = azi_a + JUMP_AZI
        w = (azi - azi_a) / (azi_b - azi_a)  # linear interpolation weight

        a_indx = get_db_indx(conv_to_db_angle(azi_a), elevation)
        b_indx = get_db_indx(conv_to_db_angle(azi_b), elevation)

        for ch in range(N_CH):
            dat_a = hrir_db[:, a_indx, ch]
            dat_b = hrir_db[:, b_indx, ch]

            if domain == "freq":
                # transform the HRIR to HRTF
                fft_a = np.fft.fft(dat_a, N_FFT)
                fft_b = np.fft.fft(dat_b, N_FFT)

                # interpolation of amplitude
                spec_a, spec_b = np.abs(fft_a), np.abs(fft_b)
                env_o = spec_a + w * (spec_b - spec_a)

                # interpolation of phase using unwrapped angles
                angle_a = np.unwrap(np.angle(fft_a))
                angle_b = np.unwrap(np.angle(fft_b))
                angle_o = angle_a + w * (angle_b - angle_a)
                phase_o = np.exp(1j * angle_o)

                # inverse transform (conjugate symmetric, real output)
                fft_out = env_o * phase_o
                dat_i = np.fft.irfft(fft_out[:N_FFT // 2 + 1], N_FFT)
                hrir[:, k, ch] = dat_i[:len_hn]
            else:
                # interpolation in time domain
                hrir[:, k, ch] = dat_a + w * (dat_b - dat_a)

    # ---------------- global scale-factor computation ----------------
    if verbose >= 2:
        print("global scale-factor")

    # global scale factor that preserves ILD differences over each channel
    scale_factor = 1.0
    hrir_dfr_eq = np.zeros((len_hn, num_uniq_azi, N_CH))
    for ch in range(N_CH):
        df_eq = dif_fld_eq[:, ch]
        for k in range(num_uniq_azi):
            h_n = hrir[:, k, ch]
            # apply diffuse field equalization
            spec = np.fft.fft(h_n, N_FFT) * df_eq
            hn_eq = np.fft.irfft(spec[:N_FFT // 2 + 1], N_FFT)
            hrir_dfr_eq[:, k, ch] = hn_eq[:len_hn]
            # L2 norm method
            scale_fac = np.sqrt(np.sum(hn_eq ** 2))
            scale_factor = max(scale_fac, scale_factor)

    # ---------------- convolution with input signal and concatenation -------
    if verbose >= 1:
        print("Computing final output signal")

    if flag_debug:
        os.makedirs(tmp_path, exist_ok=True)

    # length of each block, not bigger than a chunk
    blk_len = min(int(np.ceil(blk_dur * fs)), chunk_size)

    # length of the prev buffer for overlap-and-add
    ola_buf_len = max(blk_len, len_hn - 1)

    out_blocks = []
    prev_ola_blk = np.zeros((ola_buf_len, n_ch_out))
    resp_blk = np.zeros((blk_len, n_ch_out))
    m = 0
    chunk_cur_len = 0

    if flag_enable_xfade:
        # default cross fade length is 1 block (different value unsupported)
        xfade_len = blk_len
        xfade_sf_cur = np.linspace(0, 1, blk_len)[:, np.newaxis]
        xfade_sf_prv = np.linspace(1, 0, blk_len)[:, np.newaxis]
        fade_out_blk = None
    else:
        xfade_len = 0

    # precompute the filters per unique position for the output channels
    if n_ch_out == 2:
        filters = hrir_dfr_eq
    else:
        filters = np.mean(hrir_dfr_eq, axis=2, keepdims=True)

    # overlap and add method; elevation is fixed
    for k in range(num_azi):
        azi = array_azi[k]
        if verbose >= 2:
            print("at azimuth: %g deg" % azi, end="\r")

        ind = int(np.flatnonzero(uniq_azi_arr == azi)[0])

        # process for current angular position or move to next
        while chunk_cur_len < chunk_size + xfade_len:
            xfading_blk = chunk_cur_len >= chunk_size

            # positions on input signal (1-based, as in MATLAB)
            blk_start = 1 + m * blk_len
            blk_stop = blk_start + blk_len - 1
            # wrapping of chunk pointer to beginning of file
            if blk_start >= len_sig or blk_stop > len_sig:
                m = 0
                blk_start = 1
                blk_stop = blk_len

            inp_signal_blk = inp_signal[blk_start - 1:blk_stop]

            resp_blk = np.zeros((blk_len, n_ch_out))
            for ch in range(n_ch_out):
                hrir_eq = filters[:, ind, ch]

                # convolve with HRIR & apply global scale factor
                curr_ola_blk = np.convolve(hrir_eq, inp_signal_blk) / scale_factor

                # current frame output, overlapped with previous frame
                resp_blk[:, ch] = prev_ola_blk[:blk_len, ch] + curr_ola_blk[:blk_len]

                if not xfading_blk:
                    # part of output that overlaps with next frame
                    if blk_len == ola_buf_len:
                        prev_ola_blk[:, ch] = np.concatenate(
                            [curr_ola_blk[blk_len:], np.zeros(blk_len - len_hn + 1)])
                    else:
                        prev_ola_blk[:, ch] = curr_ola_blk[blk_len:] + np.concatenate(
                            [prev_ola_blk[blk_len:, ch], np.zeros(blk_len)])

            if flag_debug:
                tmp_file = "%s_blk_%d%s" % (subj_name, k + 1, file_extn)
                audiowrite(os.path.join(tmp_path, tmp_file), resp_blk, fs)

            # block concatenation
            if not flag_enable_xfade:
                out_blocks.append(resp_blk)
            elif not xfading_blk:
                # cross fade only when we have data from previous position
                if fade_out_blk is not None:
                    resp_blk = fade_out_blk * xfade_sf_prv + resp_blk * xfade_sf_cur
                    fade_out_blk = None
                out_blocks.append(resp_blk)
            else:
                # store current block for cross fading in the next block
                fade_out_blk = resp_blk

            chunk_cur_len += blk_len

            # pointer increment, but ensure overlay for cross fade
            if not xfading_blk:
                m += 1

        chunk_cur_len = 0

    out_sig = np.vstack(out_blocks) if out_blocks else np.zeros((0, n_ch_out))

    # ---------------- save output file ----------------
    os.makedirs(out_path, exist_ok=True)

    if verbose >= 1:
        print(" ")
        print("Speed requested: %s Actual: %s dps" % (_fmt_num(speed), _fmt_num(out_speed)))
        print("Duration requested: %s Actual: %s s"
              % (_fmt_num(tot_duration), _fmt_num(out_duration)))

    out_file_name = os.path.join(
        out_path,
        "%s%s_speed_%sdps_path_%s_res_%sdeg%s" % (
            op_filename_prefix, subj_name, _fmt_num(speed),
            "".join(str(t) for t in trajectory_list), _fmt_num(angular_res),
            file_extn))

    audiowrite(out_file_name, out_sig, fs)
    if verbose >= 1:
        print(" ")
        print("Done. Moving stimulus output saved")
        print("O/p File: %s" % out_file_name)

    return out_file_name, out_sig, fs


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Synthesize stereo audio simulating a moving sound source "
                    "using the Wisconsin HRTF database.")
    p.add_argument("--db-path", default=os.path.join(HERE, "dataset"),
                   help="path to the HRTF datasets")
    p.add_argument("--inp-path", default=os.path.join(HERE, "input"),
                   help="path to the input file folder")
    p.add_argument("--out-path", default=os.path.join(HERE, "output"),
                   help="path to store the output files")
    p.add_argument("--subj", type=int, default=1,
                   help="subject number 1-5 (afw, sjx, sos, sou, sow); 0 = average")
    p.add_argument("--speed", type=float, default=100, help="speed in deg/s")
    p.add_argument("--res", type=float, default=1, help="angular resolution in deg")
    p.add_argument("--trajectory", type=int, nargs="+", default=[1, 2, 3, 4],
                   help="trajectory list: 1 L->C, 2 C->R, 3 R->C, 4 C->L")
    p.add_argument("--input", default="Vintro.wav", help="mono input wav file name")
    p.add_argument("--prefix", default="moving_sound_subj_",
                   help="prefix for the output file name")
    p.add_argument("--duration", type=float, default=4.9, help="total duration in s")
    p.add_argument("--elevation", type=float, default=0, help="elevation in deg")
    p.add_argument("--domain", choices=["freq", "time"], default="freq",
                   help="domain of HRIR interpolation")
    p.add_argument("--xfade", action="store_true",
                   help="enable cross fade upon filter update")
    p.add_argument("--sigmoid", action="store_true",
                   help="enable sigmoid transition at lower resolutions")
    p.add_argument("--mono-out", action="store_true",
                   help="single channel output (spectrotemporal control)")
    p.add_argument("--debug", action="store_true", help="write per-block debug files")
    p.add_argument("--verbose", type=int, default=3, choices=[0, 1, 2, 3])
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    synthesize(
        db_path=a.db_path, inp_path=a.inp_path, out_path=a.out_path,
        subj_no=a.subj, speed=a.speed, angular_res=a.res,
        trajectory_list=a.trajectory, inp_file=a.input,
        op_filename_prefix=a.prefix, tot_duration=a.duration,
        elevation=a.elevation, domain=a.domain,
        flag_enable_xfade=a.xfade, flag_sigmoid_trans=a.sigmoid,
        n_ch_out=1 if a.mono_out else 2, flag_debug=a.debug, verbose=a.verbose)


if __name__ == "__main__":
    main()
