"""
Analysis methods employed all in one place. TODO make sure all
the imports of the `siff` suite are plug and play.

- sct 01/01/2025 🥳🎆
"""
from typing import Union, TYPE_CHECKING, Optional, Tuple, Callable, List, Any
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
from scipy.signal import sosfiltfilt, butter
import h5py

from siffpy import SiffReader
from sifftrac.ros import find_experiment_containing_timestamp
from siffroi import load_rois

from siffpy.siffmath import phase as siffphase
from siffpy.siffmath.fluorescence import dFoF, FluorescenceVector
from siffpy.siffmath.fluorescence.baseline_methods import nth_percentile

from siffplot.siffpy import (
    fluorescence_heatmap, plot_phase,
    add_cbar, plot_phase_heading_rolling_correlations
)

from siffplot.sifftrac import plot_fictrac_heading

from structs import (
    ExperimentSummaryStatistics, Exemplar, FlySummary, NoFileError,
    Orientation
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from siffroi.protocerebral_bridge.rois.mustache import GlobularMustache
    from sifftrac import Experiment
    from sifftrac.ros.interpreters.fictrac import FicTracInterpreter

# the flies with individual examples
PRIMARY_EJEMPLOS : List[Exemplar] = [
    Exemplar(
        name = 'pretty good',
        path = Path('2024-12-11-bergamo/2024-12-11/R60D05_jGCaMP7f_tdTomato/Fly1'),
        time_range = {
            Orientation.UPSIDE_DOWN : (60, 180),
            Orientation.RIGHT_SIDE_UP : (120, 240),
        }
    ),
    Exemplar(
        name = 'fair',
        path = Path('2024-12-11-bergamo/2024-12-11/R60D05_jGCaMP7f_tdTomato/Fly2'),
        time_range = {
            Orientation.UPSIDE_DOWN : (320, 440),
            Orientation.RIGHT_SIDE_UP : (200, 320),
        }
    ),
    Exemplar(
        name = 'terrible',
        path = Path('2024-12-13-bergamo/2024-12-13/R60D05_jGCaMP7f_tdTomato/Fly3'),
        time_range = {
            Orientation.UPSIDE_DOWN : (60, 180),
            Orientation.RIGHT_SIDE_UP : (180, 300),
        }
    )
]

def set_mpl_defaults():
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.linewidth'] = 1
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

def exemplar_to_summary(exemplar : Exemplar,
                        plot : bool = True,
                        savepath : Path = None,
                        ) -> ExperimentSummaryStatistics:
    """
    For analyzing and plotting individual sections of individual
    flies to show examples
    """
    pass

def analyze_fly(path : Union[Path, str], save_hdf : bool = True) -> FlySummary:
    """
    Fails if:
    - Can't find an upside-down AND right-side-up file
    - No ROIs found
    - No corresponding Experiment found
    """
    path = Path(path)

    # throw error if can't find either upside down or right side up
    # siff files
    try:
        upside_down_path = next(path.glob('*[Uu]pside*.siff'))
        right_side_up_path = next(path.glob('*[Rr]ight*.siff'))
    except StopIteration:
        raise NoFileError

    # Analyze the upside-down file
    upside_down = analyze_file(upside_down_path, save_hdf=save_hdf)
    print(f"Analyzed {upside_down_path}")
    # Analyze the right-side-up file

    right_side_up = analyze_file(right_side_up_path, save_hdf=save_hdf)
    print(f"Analyzed {right_side_up_path}")

    return FlySummary(
        path = path,
        upside_down= upside_down,
        right_side_up= right_side_up,
    )

def load_primary_data_structs(
        path : Union[Path, str]
    ) -> Tuple[SiffReader, 'Experiment', 'GlobularMustache']:
    """
    Returns the primary data structures used for later analysis

    # Returns

    (reader, exp, roi)
    - SiffReader - The struct for reading image data
    - Experiment - the measured data from the ROS system
    - GlobularMustache - segmentation of the bridge
    """
    path = Path(path)

    # Open the imaging data
    reader = SiffReader(path)

    # find the fictrac experiment
    try:
        exp = find_experiment_containing_timestamp(reader.filename.parent.parent.parent, reader.time_zero)
    except ValueError:
        # might be one directory up because of the silly way i organize my data
        exp = find_experiment_containing_timestamp(reader.filename.parent.parent.parent.parent, reader.time_zero)

    rois = load_rois(str(reader.filename.parent / reader.filename.stem / 'rois'))

    assert ( len(rois) > 0 )

    roi : 'GlobularMustache' = rois[0]

    roi.sort_glomeruli_by_snake()

    return reader, exp, roi


def analyze_file(
    path : Union[Path, str],
    rolling_window_seconds : Optional[float] = None,
    plot : bool = True,
    four_corr_phase : bool = True,
    save_hdf : bool = True,
    ) -> ExperimentSummaryStatistics:
    """
    Runs analyses on each individual `.siff` file and
    returns a summary of the results. Also saves plots
    in a new folder in the same directory as the file
    titled `figures`.
    """
    
    path = Path(path)

    reader, exp, roi = load_primary_data_structs(path)
    ##### Compute dFoF

    df = get_dfof(
        reader,
        roi,
        rolling_window_seconds=rolling_window_seconds,
        four_corr_phase=four_corr_phase
    )

    print(f"Computed dFoF for {reader.filename}")

    # Common filter for all analyses, just need to
    # provide the timestep size
    filter = lambda x, dt, **kwargs: sosfiltfilt( # noqa
        butter(2, 4, output = 'sos', fs = 1/dt), # 4 hz cutoff, 2nd order filter (gentle).
        x,
        **kwargs
    )

    # Seconds -- range of correlation to compute
    corr_range = 2

    lag, corr, corr_curve = compute_optimal_correlation_lag(
        df,
        exp,
        reader.time_zero,
        reader.t_axis(reference_time = 'epoch'),
        reader.dt_volume,
        corr_range = corr_range,
        filter = filter
    )

    print(f"Computed optimal lag for {reader.filename}")

    pearson_corr, heading_vel, phase_vel = pearson_phase_and_ball_vel(
        df,
        reader.t_axis(reference_time = 'epoch'),
        exp.fulltrac,
        shift_seconds= lag * reader.dt_volume,
        filter = filter,
    )

    if plot:
        plot_experiment(df, reader, exp, correlation_lag = lag, filter = filter)
        f_corr, x_corr = plt.subplots(figsize = (12, 4))
        x_corr.plot(
            np.linspace(-corr_range, corr_range, len(corr_curve)),
            corr_curve,
            color = '#000000',
        )
        x_corr.set_xlabel('Lag (sec)')
        x_corr.set_ylabel('Circular correlation')
        f_corr.savefig(
            reader.filename.parent / 'figures' / f'{reader.filename.stem}_correlation_curve.svg',
        )

        # Downsample by the sample_density factor or else you plot
        # ~10 minutes * 120 Hz = 72000 points. I chose a factor of 12
        # to be ~ 10 Hz = 6000 points.
        sample_density = 12
        f_pearson, x_pearson = plt.subplots(figsize = (2, 2))
        x_pearson.scatter(
            heading_vel[::sample_density],
            phase_vel[::sample_density],
            s = 3,
            marker = '.',
            alpha = 0.1,
            color = '#000000',
            edgecolors = None,
            linewidths = 0,
            rasterized = True,
        )
        x_pearson.set_xlabel('Ball velocity (rad/sec)')
        x_pearson.set_ylabel('Phase velocity (rad/sec)')
        x_pearson.set_aspect('equal')
        x_pearson.set_xlim(-2*np.pi, 2*np.pi)
        x_pearson.set_ylim(-2*np.pi, 2*np.pi)
        x_pearson.set_xticks([-2*np.pi, 0, 2*np.pi], ['-2π', '0', '2π'])
        x_pearson.set_yticks([-2*np.pi, 0, 2*np.pi], ['-2π', '0', '2π'])
        x_pearson.spines['top'].set_visible(False)
        x_pearson.spines['right'].set_visible(False)
        f_pearson.tight_layout()
        f_pearson.savefig(
            reader.filename.parent / 'figures' / f'{reader.filename.stem}_pearson.svg',
            dpi=300,
            transparent = True,
        )
        print (f"Plotted {reader.filename}")

    if save_hdf:
        
        phase = siffphase.phase_estimates.pva(
            df,
            # filter(df, reader.dt_volume, axis = 1),
            normalized = False,
            angle_coords = df.angle,
        )

        rolling_circ_corr = plot_phase_heading_rolling_correlations(
            None,
            phase[lag:],
            reader.t_axis(reference_time = 'epoch')[:-lag], # treat as if the phase is moved ahead
            exp.fulltrac.heading,
            exp.fulltrac.timestamps,
            reader.time_zero,
            time_windows_in_sec = [2,],
            rolling_mean_width_sec = 10,
            correlation_method="Fisher",
        )[0]

        # number of bins = 2 seconds
        n_bins = int(2.0 / (np.mean(np.diff(exp.fulltrac.timestamps))*1e-9))
        start_bin = n_bins // 2
        end_bin = -(n_bins // 2) if n_bins % 2 == 0 else -(n_bins//2 + 1)

        circ_corr_timestamps = exp.fulltrac.timestamps[start_bin:end_bin]

        dfof_columns = {
            f'dfof_col_{i}' : df[i] for i in range(len(df))
        }

        pd.DataFrame(
            {
                **dfof_columns,
                'phase' : np.angle(phase),
                'timestamps' : reader.t_axis(reference_time = 'epoch'),
            }
        ).to_hdf(
            f'{reader.filename.parent / reader.filename.stem}_imaging_timeseries.hdf',
            key = 'imaging_data',
            mode = 'w',
        )

        pd.DataFrame(
            {
                'heading_vel' : heading_vel,
                'phase_vel' : phase_vel,
            }
        ).to_hdf(
            f'{reader.filename.parent / reader.filename.stem}_phase_and_heading_vel_above_criterion.hdf',
            key = 'velocities',
            mode = 'w',
        )

        pd.DataFrame(
            {
                'timestamps' : circ_corr_timestamps,
                'rolling_circ_phase' : rolling_circ_corr,
            }
        ).to_hdf(
            f'{reader.filename.parent / reader.filename.stem}_rolling_circ_corr.hdf',
            key = 'rolling_correlation',
            mode = 'w',
        )

        pd.DataFrame(
            {
                'fictrac_heading' : exp.fulltrac.heading,
                'timestamps' : exp.fulltrac.timestamps,
            }
        ).to_hdf(
            f'{reader.filename.parent / reader.filename.stem}_behavior_timeseries.hdf',
            key = 'behavior_data',
            mode = 'w',
        )
        # with h5py.File(reader.filename.parent / f'{reader.filename.stem}_summary.hdf', 'w') as f:
        #     imaging_group = f.create_group('imaging_data')
        #     imaging_group.create_dataset(
        #         'df_over_f0',
        #         data = np.asarray(df),
        #     )

        #     imaging_group.create_dataset(
        #         'f0',
        #         data = df.F0,
        #     )

        #     imaging_group.create_dataset(
        #         'roi_angle',
        #         data = df.angle,
        #     )
        #     imaging_group.create_dataset(
        #         'phase',
        #         data = np.angle(phase),
        #     )

        #     imaging_group.create_dataset(
        #         'timestamps',
        #         data = reader.t_axis(reference_time = 'epoch'),
        #         dtype = 'uint64',
        #     )

        #     behavior_group = f.create_group('behavior_data')
        #     behavior_group.create_dataset(
        #         'fictrac_heading',
        #         data = exp.fulltrac.heading,
        #     )

        #     behavior_group.create_dataset(
        #         'timestamps',
        #         data = exp.fulltrac.timestamps,
        #         dtype = 'uint64',
        #     )

    return ExperimentSummaryStatistics(
        heading_corr = corr,
        optimal_lag_timebins = lag,
        optimal_lag_seconds = lag*reader.dt_volume,
        correlation_lag_tseries = None,
        pearson_phase_vel = pearson_corr,
        # masks = roi.subroi_masks
    )

def get_dfof(
        reader : SiffReader,
        roi : 'GlobularMustache',
        rolling_window_seconds : Optional[float] = None,
        four_corr_phase : bool = True
    )-> FluorescenceVector:

    sorted_subrois = roi.subROIs

    # Make sure it starts with the left glomerulus,
    # y axis should be decreasing.
    if np.diff([subroi.center()[0] for subroi in sorted_subrois]).sum() > 0:
        sorted_subrois = sorted_subrois[::-1]

    # Reassign the sorted subrois so the ROI object is updated
    roi.subROIs = sorted_subrois

    sorted_subrois_timeseries = reader.sum_masks(
        np.array([roi.mask for roi in sorted_subrois])
    )

    rolling_window_frames = rolling_window_seconds//reader.dt_volume if rolling_window_seconds is not None else None

    df = dFoF(np.array(sorted_subrois_timeseries), rolling_window = rolling_window_frames, Fo = nth_percentile, n = 5, ignore_zeros = True)

    # Assign a phase component to each glomerulus
    if four_corr_phase:
        # uses the phase from FourCorr, sets the leftmost glomerulus to -pi
        df.angle = np.array([np.exp(1j*subroi.phase)/np.exp(1j*(sorted_subrois[0].phase-np.pi)) for subroi in sorted_subrois])

        # ensure the phase is increasing as you move left to right
        if np.angle(df.angle[1]/df.angle[0]) > 0:
            df.angle = np.conj(df.angle)

    else:
        # Assumes evenly spaced, equally sized on both sides of bridges
        angles = np.linspace(0, 2*np.pi, len(sorted_subrois), endpoint = False)
        angles = np.append(angles[::2], angles[1::2])
        df.angle = angles
    
    return df

def plot_exemplar(
    exemplar : Exemplar,
    root_path : Path,
):
    """
    For plotting example sections of example flies.

    Yes, bad style, highly repetitive, nested functions, just trying to get it done.
    Sorry future reader, most sorry to future-me tweaking analysis
    variables and then forgetting to do it here...
    """
    path = root_path / exemplar.path

    upside_down_path = next(path.glob('*[Uu]pside*.siff'))
    right_side_up_path = next(path.glob('*[Rr]ight*.siff'))

    def filewise_exemplar(path : Path, bounds : Tuple[float, float]):
        """ Analyze the exemplar region within this file """

        reader, exp, roi = load_primary_data_structs(path)

        fig, ax = plt.subplots(nrows=3,ncols=1, figsize=(12,4), sharex = True)
        ax: List['Axes']

        df = get_dfof(
            reader,
            roi,
            rolling_window_seconds = None,
            four_corr_phase = True
        )

        image_time = reader.t_axis(reference_time = 'epoch')
        tzero = reader.time_zero

        filter = lambda x, dt, **kwargs: sosfiltfilt( # noqa
            butter(2, 4, output = 'sos', fs = 1/dt),
            x,
            **kwargs
        )

        lag, corr, _ = compute_optimal_correlation_lag(
            df,
            exp,
            tzero,
            image_time,
            reader.dt_volume,
            corr_range = 2, # seconds
            filter = filter
        )

        heatmesh = fluorescence_heatmap(
            ax[0],
            filter(df, np.mean(np.diff(image_time))*1e-9, axis = 1),
            # image_time[plot_times_im],
            image_time,
            time_zero = tzero,
            cmap = 'Blues',
            vmin = -0.0,
            vmax = 4.0,
            add_f0_bar = False,
            rasterized = True,
        )

        add_cbar(
            fig,
            ax[0],
            heatmesh,
            position = 'left',
        )

        phase = siffphase.phase_estimates.pva(
            filter(df, np.mean(np.diff(image_time))*1e-9, axis = 1),
            normalized = False,
            angle_coords = df.angle,
        )

        # The "heading" here is not actually the heading,
        # because our camera is facing the _front_ of the fly!
        # So its "heading" rotates the opposite direction of true
        # heading.
        plot_fictrac_heading(
            exp.fulltrac,
            ax[1],
            tzero,
            rasterized = True,
        )

        ax[1].set_ylabel('Ball orientation')

        plot_phase(
            ax[1],
            phase,
            image_time,
            tzero,
            rasterized = True,
            markersize = 0.3,
        )

        ax[1].sharex(ax[0])

        n_steps = lag
        plot_phase_heading_rolling_correlations(
            ax[2],
            phase[n_steps:],
            image_time[:-n_steps],
            exp.fulltrac.heading,
            exp.fulltrac.datetimes.values,
            tzero,
            time_windows_in_sec = [2,],
            rolling_mean_width_sec = 10,
            rasterized = True,
            colors = ['#000000'],
        )

        ax[2].legend().set_visible(False)

        #add a small axis below for the scalebar
        sbar_axes : 'Axes' = fig.add_axes([0.0, -0.1, 1.0, 0.1])
        sbar_axes.sharex(ax[0])
        sbar_axes.set_xlim(*bounds)
        sbar_axes.plot(
            [bounds[0], bounds[0] + 10],
            [0, 0],
            color = '#000000',
            linewidth = 1
        )
        sbar_axes.text(
            bounds[0] + 5,
            0.5,
            '10 sec',
            ha = 'center',
            va = 'center',
            fontsize = 8,
        )
        sbar_axes.spines['top'].set_visible(False)
        sbar_axes.spines['right'].set_visible(False)
        sbar_axes.spines['left'].set_visible(False)
        sbar_axes.spines['bottom'].set_visible(False)
        sbar_axes.set_yticks([])
        sbar_axes.set_yticklabels([])
        sbar_axes.set_xticks([])
        sbar_axes.set_xticklabels([])

        ax[-1].set_xlim(*bounds)
        ax[-1].set_xticks([])

        if not (reader.filename.parent / 'figures').exists():
            (reader.filename.parent / 'figures').mkdir()
        if not (reader.filename.parent / 'figures' / 'exemplars').exists():
            (reader.filename.parent / 'figures' / 'exemplars').mkdir()
        
        fig.tight_layout()

        fig.savefig(
            str(reader.filename.parent / 'figures' / 'exemplars' / (reader.filename.stem + '.svg')),
            bbox_inches = 'tight',
            transparent = True,
            dpi = 300,
        )
        # ax[-1].plot(
        #     [to_image_time(bounds[0]), to_image_time(bounds[0]) + 10],
        #     [0, 0],
        #     color = '#000000',
        #     linewidth = 1
        # )
    print(f"Plotting exemplars for {exemplar.name} at {path}")
    filewise_exemplar(upside_down_path, exemplar.time_range[Orientation.UPSIDE_DOWN])
    filewise_exemplar(right_side_up_path, exemplar.time_range[Orientation.RIGHT_SIDE_UP])    

def plot_experiment(
        df : FluorescenceVector,
        reader : SiffReader,
        exp : 'Experiment',
        correlation_lag : int = 0,
        filter : Callable = None,
        **kwargs
    ):
    """
    Makes a 3-panel plot of key experiment features
    """
    fig, ax = plt.subplots(nrows=3,ncols=1, figsize=(12,4), sharex = True)
    try:
        fig.suptitle(exp.genotype + ' : ' + exp.notes, fontsize=16)
    except Exception:
        pass

    image_time = reader.t_axis(reference_time = 'epoch')
    dt_image = np.mean(np.diff(image_time))*1e-9

    tzero = reader.time_zero

    heatmesh = fluorescence_heatmap(
        ax[0],
        filter(df, dt_image, axis = 1),
        image_time,
        time_zero = tzero,
        cmap = 'Blues',
        vmin = -0.0,
        vmax = 3.0,
        rasterized = True,
    )

    add_cbar(
        fig,
        ax[0],
        heatmesh,
        position = 'left',
        #**kwargs
    )

    phase = siffphase.phase_estimates.pva(
        filter(df, dt_image, axis = 1),
        normalized = False,
        angle_coords= df.angle, # to just use evenly spaced, make this None
    )

    # The "heading" here is not actually the heading,
    # because our camera is facing the _front_ of the fly!
    # So its "heading" rotates the opposite direction of true
    # heading.
    plot_fictrac_heading(
        exp.fulltrac,
        ax[1],
        tzero,
        rasterized = True,
    )

    ax[1].set_ylabel('Ball orientation')

    plot_phase(
        ax[1],
        phase,
        image_time,
        tzero,
        rasterized = True,
        markersize = 0.3,
    )

    ax[1].sharex(ax[0])

    n_steps = correlation_lag
    plot_phase_heading_rolling_correlations(
        ax[2],
        phase[n_steps:],
        image_time[:-n_steps],
        exp.fulltrac.heading,
        exp.fulltrac.datetimes.values,
        tzero,
        time_windows_in_sec = [2,],
        rolling_mean_width_sec = 10,
        rasterized = True,
        colors = ['#000000'],
        # correlation_method = "Jammalamadaka",
    )

    ax[2].legend().set_visible(False)

    ax[-1].set_xticks(np.arange(0,(image_time - tzero)[-1]/1e9, 500).tolist())
    ax[-1].set_xlabel("Time (sec)")
    ax[-1].set_xlim(tzero, (image_time - tzero)[-1]/1e9)

    view_scale = (0, 900)
    ax[-1].set_xlim(*view_scale)

    if not (reader.filename.parent / 'figures').exists():
        (reader.filename.parent / 'figures').mkdir()

    fig.tight_layout()

    fig.savefig(
        str(reader.filename.parent / 'figures' / (reader.filename.stem + '.svg')),
        bbox_inches = 'tight',
        transparent = True,
        dpi = 300,
    )

    fig.savefig(
        str(reader.filename.parent / 'figures' / (reader.filename.stem + '.png')),
        bbox_inches = 'tight',
        transparent = True,
        dpi = 300,
    )

def compute_optimal_correlation_lag(
        df : FluorescenceVector,
        exp : 'Experiment',
        tzero : int,
        image_time : np.ndarray,
        dt_volume : float,
        time_window_in_sec : float = 2,
        corr_range : float = 2,
        filter : Callable = None
) -> Tuple[int, float, np.ndarray]:
    """
    # Returns
    (optimal_lag, optimal_corr, correlation_curve)
    - Optimal lag in timebins
    - Optimal correlation coefficient
    - Correlation curve (correlation for each lag)
    """
    exp_start = np.where(
        (exp.fulltrac.datetimes 
        - pd.to_datetime(tzero, unit = 'ns').tz_localize('UTC')
        ).values.astype(int) > 0
    )[0][0]

    ten_minutes = np.where(
        (exp.fulltrac.datetimes
        - pd.to_datetime(tzero, unit = 'ns').tz_localize('UTC')
        ).values.astype(int) > 10*60*1e9
    )[0][0]

    dt_image = np.mean(np.diff(image_time))*1e-9

    phase = siffphase.phase_estimates.pva(
        filter(df, dt_image, axis = 1),
        normalized = False,
        angle_coords = df.angle,
    )

    steps = list(range(int(-corr_range/dt_volume), int(corr_range/dt_volume)))

    corr_series = [
        plot_phase_heading_rolling_correlations(
            None,
            phase[n_steps:] if n_steps >= 0 else phase[:n_steps],
            image_time[:-n_steps] if n_steps > 0 else image_time[-n_steps:],
            exp.fulltrac.heading,
            exp.fulltrac.datetimes.values,
            tzero,
            time_windows_in_sec = [time_window_in_sec,],
            rolling_mean_width_sec = 10,
            # correlation_method = "Jammalamadaka",
            # rasterized = True,
        )[0][exp_start:ten_minutes] # only take timesteps after the fulltrac experiment has started
        for n_steps in steps
    ]

    step_val = np.argmax(np.abs(np.mean(corr_series,axis = 1)))

    return (steps[step_val], np.mean(corr_series,axis = 1)[step_val], np.mean(corr_series,axis = 1))
    
def pearson_phase_and_ball_vel(
    df : 'FluorescenceVector',
    image_time : np.ndarray, # nanoseconds_since_epoch
    fulltrac : 'FicTracInterpreter',
    shift_seconds : float = 0,
    filter : Callable = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Computes the Pearson correlation between the phase and the ball velocity,
    returning the correlation coefficient and the filtered + upsampled
    phase and ball velocity time series. Both are filtered forward and
    backward with a first order Butterworth filter.

    # Returns
    (pearson_corr, diff_filt_heading, diff_filt_phase)
    - Pearson correlation coefficient
    - Filtered and upsampled ball velocity
    - Filtered and upsampled phase
    """

    dt_imaging = np.mean(np.diff(image_time))*1e-9

    phase = siffphase.phase_estimates.pva(
        filter(df, dt_imaging, axis = 1),
        normalized = False,
        angle_coords = df.angle,
    )

    def upsample_to_experiment(z):
        return np.interp(
            fulltrac.timestamps.values/1e9,
            (image_time/1e9) - shift_seconds,
            z
        )
    
    interpd_angle = upsample_to_experiment(np.unwrap(phase.angle))
    interpd_error = upsample_to_experiment(phase.error_array)
    interpd_peak = upsample_to_experiment(filter(df.max(axis = 0), dt_imaging))
    
    # points that we include in the analysis. Everything skips the first
    # element because we're taking the diff just before we apply the mask.
    timestamps_valid = (
        (fulltrac.timestamps.values[1:] > image_time[0]) # during imaging
        * (fulltrac.timestamps.values[1:] < (image_time[0] + 10 * 60 * 1e9)) # first ten minutes// first five minutes
        * (interpd_error[:-1] < np.pi/3) # phase estimate is "crisp" enough (FWHM < 60 degrees, less than half of bridge is bright)
        * (interpd_peak[:-1] > 1.0) # brightest column dF/F > 1
    )

    dt_behavior = np.mean(np.diff(fulltrac.timestamps.values/1e9))
    behavior_filt = lambda x : filter(x, dt_behavior) # noqa

    # diff BEFORE subsampling
    diff_filt_heading = np.diff(behavior_filt(np.unwrap(fulltrac.heading)))[timestamps_valid]/dt_behavior
    diff_filt_phase = np.diff(interpd_angle)[timestamps_valid]/dt_behavior # it's upsampled!

    return (
        np.corrcoef(diff_filt_heading, diff_filt_phase)[0,1],
        diff_filt_heading,
        diff_filt_phase,
    )

def plot_exemplars(main_path : Path):
    """
    For plotting example sections of example flies.
    """
    for exemplar in PRIMARY_EJEMPLOS:
        plot_exemplar(exemplar, main_path)


def main(main_path : Path, export_to_hdf : bool = True):
    """ Step down the directory tree and all subdirectories
    and analyze anything that behaves like
    a fly in terms of file structure """
    set_mpl_defaults()
    flies = []
    for putative_fly in main_path.rglob('**'):
        if not putative_fly.is_dir():
            continue
        try:
            fly_summary = analyze_fly(putative_fly)
            print("Analyzed whole fly", putative_fly)
            fly_summary.save()
            flies.append(fly_summary)
        except Exception as e:
            # Only print errors for actual valid flies.
            if not isinstance(e, NoFileError):
                print(f"Error analyzing {putative_fly}")
                print(e)

    f_ccor,x_ccor  = plt.subplots()
    f_pcor, x_pcor = plt.subplots()
    for fly in flies:
        x_ccor.plot(
            [0, 1],
            [fly.upside_down.heading_corr, fly.right_side_up.heading_corr],
            'o-',
            color = '#888888',
        )
        x_pcor.plot(
            [0, 1],
            [fly.upside_down.pearson_phase_vel, fly.right_side_up.pearson_phase_vel],
            'o-',
            color = '#888888',
        )

    x_ccor.set_xticks([0,1], ['Upside-down', 'Right-side-up'])
    x_ccor.set_ylabel('Circular correlation between phase and ball-heading')
    x_ccor.set_yticks([-1, -0.5, 0, 0.5, 1.0])
    x_ccor.set_ylim(-1, 1)

    x_pcor.set_xticks([0,1], ['Upside-down', 'Right-side-up'])
    x_pcor.set_ylabel('Pearson correlation between phase and ball-heading')
    x_pcor.set_yticks([-1, -0.5, 0, 0.5, 1.0])
    x_pcor.set_ylim(-1, 1)

    f_ccor.savefig(main_path / 'summary.svg')
    f_pcor.savefig(main_path / 'summary_pearson.svg')

if __name__ == '__main__':
    import sys

    # first argument is the path containing all the flies
    if any([arg in ['-h', '--help'] for arg in sys.argv]):
        print("Usage: python analyze_fly.py <path>")
        print("or python analyze_fly.py --exemplars <path>")
        exit()

    if '--exemplars' in sys.argv:
        if not len(sys.argv) == 3:
            main_path = '/Volumes/2024_/upside_down'
        else:
            main_path = sys.argv[2]
        main_path = Path(main_path)
        plot_exemplars(main_path)
        exit()

    if not len(sys.argv) == 2:
        # default for my computer.
        main_path = '/Volumes/2024_/upside_down'
    else:
        main_path = sys.argv[1]
    main_path = Path(main_path)
    main(main_path, export_to_hdf = True)