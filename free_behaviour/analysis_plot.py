import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import cv2
import skimage
import math
import pandas as pd
import scipy as sc
from tqdm import tqdm
import subprocess
import tifffile
import random
import matplotlib.gridspec as gridspec

from scipy import ndimage

import functions as fc
import plotting_help as ph
import process_data

fly_orientation_color_dict = {
    "up": ph.orange,
    # "down": ph.blue,
    # "down": "#399bc4",
    "down": "#008E99",
    "side": "w",
    "undefined": "w",
    "vertical1": ph.orange,
    "vertical2": "#008E99",
}
genotype_color_dict = {
    "nsybPhiC31_VT000355_VT037220_SPARC_D_CsChrimson": "k",
    "nsybPhiC31_27E08_VT037220_SPARC_D_CsChrimson": "k",
    "SPARC_D_CsChrimson": "grey",
    "nsybPhiC31_empty_AD_DBD_SPARC_D_CsChrimson": "grey",
    "nsybPhiC31_SS00730_SPARC_D_CsChrimson": "k",
    "SS00730_SPARC_D_CsChrimson": "grey",
    "nsybPhiC31_SS46517_SPARC_D_CsChrimson": "#008080",
    "nsybPhiC31_27E08_VT037220_SPARC_D_CsChrimson_reg_food": "#4f4e4e",
    "nsybPhiC31_SS02239_SPARC_D_CsChrimson": ph.green,
    "nsybPhiC31_91D10_86B06_SPARC_I_CsChrimson": ph.purple,
    "nsybPhiC31_empty_AD_DBD_SPARC_I_CsChrimson": "grey",
    "nsybPhiC31_VT065306_VT029306_SPARC_I_CsChrimson": ph.purple,
    "nsybPhiC31_SS46524_SPARC_D_CsChrimson": "#008080",
}

# body_part_color_dict = {
#     0: "#8cdb81",  # head
#     1: "#cfaa6b",  # tail
#     2: "#91e5ed",  # (L)
#     3: "#e291ed",  # (R)
# }


body_part_color_dict = {
    0: "#2AB242",  # head
    1: "#FFF036",  # tail
    2: "#C49A6C",  # (L)
    3: "#FF66CC",  # (R)
}


def get_binned_df(
    df, bin_values, labels, query=None, id_vars=None, metrics=None, observed=True
):
    """
     Bins specified columns in df using pd.cut
     Then, metric is applied to values of labels that fall within each bin
     (similar to scipy binned_statistic_2d)

    :param df: Pandas DataFrame
    :param bin_values: dictionary mapping column name  to bins
    :param labels: list of column names to apply metric
    :param metric: function to apply to labels
    :param query :string to query df prior to binning
    :param id_vars: list of id columns for pd.melt

    :returns binned_df: Pandas DataFrame

    """

    df = df.copy()
    if query is not None:
        df = df.query(query)
    if id_vars is None:
        id_vars = ["unique_fly_id"]
    if metrics is None:
        metrics = {"mean": np.nanmean}

    id_vars_melt = id_vars.copy()
    id_vars_melt = id_vars_melt + list(bin_values.keys())
    melted_df = pd.melt(df, id_vars=id_vars_melt, value_vars=labels)

    # get binned data
    groupby_vars = id_vars.copy()
    groupby_vars.append("variable")
    for bin_label, bins in bin_values.items():
        if bins is None:
            print("need to set bins")
        melted_df[bin_label + "_bin"] = pd.cut(melted_df[bin_label], bins=bins)
        groupby_vars.append(bin_label + "_bin")

    # binned_df = melted_df.groupby(groupby_vars, observed=observed).agg(
    #     mean_value=("value", metric)
    # )

    binned_df = melted_df.groupby(groupby_vars, observed=observed).apply(
        lambda x: pd.Series(
            {col_name: metric(x["value"]) for col_name, metric in metrics.items()}
        )
    )
    binned_df.reset_index(inplace=True)

    # gets bin center
    for bin_label, bins in bin_values.items():
        binned_df[bin_label + "_bin_center"] = binned_df[bin_label + "_bin"].apply(
            lambda x: np.round(x.mid, 2)
        )

    # drops multi index, note that "xstim" and "value" refer to mean, maybe way to add it to col name?
    # binned_df=binned_df.droplevel(axis=1,level=1)

    return binned_df


def get_trial_mean_signals(
    flies, trials_summary_df, groups=None, value_vars=None, query=None
):

    if groups is None:
        groups = ["trial_orientation"]

    if value_vars is None:
        value_vars = ["dtheta", "forw_speed", "abs_dtheta"]

    if query is None:
        query = ""

    id_vars = ["genotype", "unique_fly_id", "trial_time"] + groups

    melted_df = pd.melt(
        pd.merge(
            flies.df.query("trial_id!=0" + query),
            trials_summary_df.filter(
                [
                    "unique_trial_id",
                    "trial_orientation",
                    "exp_name",
                    "trial_led_intensity",
                ]
            ),
        ),
        id_vars=id_vars,
        value_vars=value_vars,
    )

    fly_mean_df = (
        melted_df.groupby(
            id_vars + ["variable"],
            observed=True,
        )
        .agg(
            mean=("value", np.nanmean),
            sem=("value", lambda x: sc.stats.sem(x, nan_policy="omit")),
        )
        .reset_index()
    )

    genotype_mean_df = (
        fly_mean_df.groupby(
            ["genotype", "trial_time", "variable"] + groups, observed=True
        )
        .agg(
            mean=("mean", np.nanmean),
            sem=("mean", lambda x: sc.stats.sem(x, nan_policy="omit")),
        )
        .reset_index()
    )

    return fly_mean_df, genotype_mean_df


def get_trial_mean_during(flies, trials_summary_df, query=None, groups=None):
    # copy pasted from above function, consolidate!
    # actually I already compute the trial mean in trials_summary_df, yikes!
    if groups is None:
        groups = ["trial_orientation"]

    id_vars = ["genotype", "unique_fly_id", "trial_time"] + groups

    if query is None:
        query = ""

    melted_df = pd.melt(
        pd.merge(
            flies.df.query("trial_id!=0 & led==True" + query),
            trials_summary_df.filter(
                [
                    "unique_trial_id",
                    "trial_orientation",
                    "exp_name",
                    "trial_led_intensity",
                ]
            ),
        ),
        id_vars=id_vars,
        value_vars=["abs_dtheta", "dtheta", "forw_speed"],
    )

    fly_mean_df = (
        melted_df.groupby(
            ["genotype", "unique_fly_id"] + groups + ["variable"],
            observed=True,
        )
        .agg(
            mean=("value", np.nanmean),
            sem=("value", lambda x: sc.stats.sem(x, nan_policy="omit")),
        )
        .reset_index()
    )

    genotype_mean_df = (
        fly_mean_df.groupby(["genotype", "variable"] + groups, observed=True)
        .agg(
            mean=("mean", np.nanmean),
            sem=("mean", lambda x: sc.stats.sem(x, nan_policy="omit")),
        )
        .reset_index()
    )

    return fly_mean_df, genotype_mean_df


def plot_frame(
    flies,
    exp_name,
    frame,
    fly_id,
    rotate=True,
    plot_pts=False,
    plot_orientation=False,
    plot_pts_kws=None,
    pad=70,
    figsize=None,
    dpi=None,
    adjust=None,
):
    if figsize is None:
        figsize = [1.5, 1.5]
    if plot_pts_kws is None:
        plot_pts_kws = {"s": 20}
    # Plots single frame of movie
    temp_df = flies.df.query(
        f"exp_name=='{exp_name}' & fly_id=={fly_id} & frame_id=={frame}"
    ).copy()
    theta = temp_df["theta"].values[0]
    x_center = temp_df["x"].values[0]
    y_center = temp_df["y"].values[0]
    exp = flies.exp_dict[exp_name]
    cap = cv2.VideoCapture(exp.paths["video_avi"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    res, frame = cap.read()
    if rotate:
        frame = skimage.transform.rotate(
            frame, np.rad2deg(theta + np.pi / 2.0), center=(x_center, y_center)
        )
    if adjust == "gamma":
        frame = skimage.exposure.adjust_gamma(frame, gamma=1.2, gain=1.5)

    if dpi is None:
        dpi = ph.dpi
    plt.figure(1, figsize, dpi=dpi)
    plt.imshow(frame)
    plt.xlim([x_center - pad, x_center + pad])
    plt.ylim([y_center - pad, y_center + pad])
    if plot_pts:
        for i in range(4):
            x = temp_df[f"pt_{i}_x"].values[0]
            y = temp_df[f"pt_{i}_y"].values[0]
            if rotate:
                x_new, y_new = fc.rotate(
                    (x_center, y_center), (x, y), -theta - (np.pi / 2.0)
                )
                plt.scatter(x_new, y_new, color=body_part_color_dict[i], **plot_pts_kws)
            else:
                plt.scatter(x, y, color=body_part_color_dict[i], **plot_pts_kws)
    if plot_orientation:
        if rotate:
            theta = -np.pi / 2.0
        dx, dy = fc.polar2cart(20, theta)
        plt.arrow(x_center, y_center, dx=dx, dy=dy, head_width=2, color="#41914D")

    # we invert because OpenCv and matplotlib use diff coordinate conventions
    ax = plt.gca()
    ax.invert_yaxis()
    ax.axis("off")

    # plt.show()


def make_fly_movie(
    flies,
    exp_name,
    fly_id,
    draw_stim=False,
    t_list=None,
    draw_orientation=False,
    savepath=None,
    pad=70,
    rotate=False,
    draw_pts=True,
    center="body",
    opencv=True,
    timestamp=True,
    fname=None,
):
    exp = flies.exp_dict[exp_name]
    cap = cv2.VideoCapture(exp.paths["video_avi"])

    if fname is None:
        if t_list is not None:
            save_filename = (
                f"{savepath}/{exp_name}_{fly_id}_{t_list[0]}_{t_list[1]}.avi"
            )
        else:
            save_filename = f"{savepath}/{exp_name}_{fly_id}.avi"
    else:
        save_filename = f"{savepath}/{fname}"

    if opencv:
        # fourcc, fps, FrameSize
        result = cv2.VideoWriter(
            save_filename,
            fourcc=cv2.VideoWriter_fourcc(*"MJPG"),
            fps=30,
            frameSize=(2 * pad, 2 * pad),
        )
    else:

        # cmd= [
        #     "ffmpeg",
        #     "-y",
        #     "-f", "rawvideo",
        #     "-vcodec", "rawvideo",
        #     "-pix_fmt", "rgb24",
        #     "-s", f"{2*pad}x{2*pad}",
        #     "-r", "30",
        #     "-i", "-",
        #
        #     "-an",
        #
        #     "-c:v", "libx264",
        #     "-preset", "veryslow",
        #     "-crf", "10",      # visually lossless
        #     "-pix_fmt", "yuv420p",
        #
        #     "-movflags", "+faststart",
        #
        #     f"{save_filename}",
        # ]
        #

        # NOTE: these settings aren't QT compatible but you can convert it after in iMovie
        # I had a hard time finding settings that wouldn't make the drawn
        cmd = [
            # h264 is better but could not open in MATLAB
            "ffmpeg",
            "-y",
            # '-hwaccel', 'cuda',
            # '-hwaccel_output_format', 'cuda',
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{2 * pad}x{2 * pad}",
            "-r",
            f"{30}",
            "-pix_fmt",
            "rgb24",
            "-i",
            "-",
            "-an",
            # "-vcodec",
            # "mjpeg",
            "-vcodec",
            "libx264",
            "-preset",
            "veryslow",  # or "veryslow" for smaller files
            "-crf",
            "0",  # 0–18 = visually lossless
            "-pix_fmt",
            "yuv444p",  # "-q:v", # "1",
            f"{save_filename}",
        ]
        pipe = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    temp_df = (
        flies.df.query(f"fly_id=={fly_id} & exp_name=='{exp_name}'")
        .copy()
        .reset_index()
    )
    if t_list is None:
        t_list = range(len(temp_df))
    else:
        t_list = range(t_list[0], t_list[1])

    with tqdm(total=len(t_list), position=0, leave=True) as pbar:
        for iframe in t_list:
            if center == "body":
                x_center = int(temp_df["x"][iframe])
                y_center = int(temp_df["y"][iframe])
            elif center == "head":
                x_center = int(temp_df["pt_0_x"][iframe])
                y_center = int(temp_df["pt_0_y"][iframe])
            elif center == "chamber":
                plate_fly_id = flies.exp_dict[exp_name].fly_id_to_plate_fly_id_dict[
                    fly_id
                ]
                arena_coords = flies.exp_dict[exp_name].arena_dict[str(plate_fly_id)]
                x_center = int(
                    ((arena_coords["pt2"][0] - arena_coords["pt1"][0]) / 2)
                    + arena_coords["pt1"][0]
                )
                y_center = int(
                    ((arena_coords["pt2"][1] - arena_coords["pt1"][1]) / 2)
                    + arena_coords["pt1"][1]
                )
            cap.set(cv2.CAP_PROP_POS_FRAMES, iframe)
            res, frame = cap.read()

            theta = temp_df["theta"][iframe]

            # rotate image
            if rotate:
                frame = skimage.transform.rotate(
                    frame,
                    np.rad2deg(theta),
                    preserve_range=True,
                    center=(x_center, y_center),
                )
                frame = frame.astype(np.uint8)

            # draw orientation
            if draw_orientation:
                arrow_length = 7
                dx, dy = fc.polar2cart(arrow_length, theta)
                endpoint = (int(x_center + dx), int(y_center + dy))
                frame = cv2.arrowedLine(
                    frame,
                    (x_center, y_center),
                    endpoint,
                    ph.hex_to_rgb("#34ebd2"),
                    1,
                    tipLength=0.5,
                )

            #             frame = cv2.circle(frame, endpoint, radius=1, color=hex_to_rgb('#34ebd2'), thickness=-1)

            if draw_pts:
                # draw points, only w
                for i in range(4):
                    x = int(temp_df[f"pt_{i}_x"][iframe])
                    y = int(temp_df[f"pt_{i}_y"][iframe])
                    frame = cv2.circle(
                        frame,
                        (x, y),
                        radius=1,
                        color=ph.hex_to_rgb(body_part_color_dict[i]),
                        thickness=-1,
                    )

            # crop image
            frame = frame[
                y_center - pad : y_center + pad, x_center - pad : x_center + pad
            ]

            if timestamp:
                # add timestamp
                t = np.round(temp_df["t"][iframe], 3)
                frame = cv2.putText(
                    frame,
                    str(t),
                    (10, 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.25,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
            if draw_stim:
                if temp_df["led"][iframe]:
                    w, h, _ = np.shape(frame)
                    frame = cv2.rectangle(
                        frame, (w - 20, 10), (w - 10, 20), ph.hex_to_rgb("#fc0303"), -1
                    )

            if opencv:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result.write(frame)
            else:
                # convert to RGB
                # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pipe.stdin.write(frame.tobytes())
                pipe.stdin.flush()
            pbar.update(1)
            # Check for the 'q' key press to exit the loop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if opencv:
        result.release()
    else:
        pipe.stdin.close()
        pipe.wait()


def plot_IHC(
    fname,
    method="stretch",
    border=10,
    shift_x=0,
    shift_y=0,
    scale_bar=True,
    scale_bar_microns=20,
    figsize=[1, 1],
    dpi=None,
):
    if dpi is None:
        dpi = ph.dpi
    plt.figure(1, figsize=figsize, dpi=dpi)
    img = skimage.io.imread(fname)
    # max intensity
    img = np.max(img[:, 0, :, :], axis=0)
    # crop
    if border is not None:
        img = img[
            border + shift_y : -border + shift_y, border + shift_x : -border + shift_x
        ]
    if method == "stretch":
        # Contrast stretching
        p2, p98 = np.percentile(img, (2, 98))
        img = skimage.exposure.rescale_intensity(img, in_range=(p2, p98))
    elif method == "adaptive_equalization":
        # Adaptive Equalization
        img = skimage.exposure.equalize_adapthist(img, clip_limit=0.03)

    plt.imshow(img, cmap=plt.cm.Greys)

    ax = plt.gca()
    if scale_bar:
        # silly to read image twice
        with tifffile.TiffFile(fname) as tif:
            metadata = tif.lsm_metadata
            microns_per_pixel = metadata["VoxelSizeX"] * 1000000
            scale_bar_pixels = scale_bar_microns / microns_per_pixel
            tif.close()

        ph.add_scalebar(ax, sizex=scale_bar_pixels, barwidth=0.5 * figsize[1], pad=1)
    #     ax.set_title(f"fly {data['fly_id'].values[0]} \n PFL3 R-L: {data['RML_diff'].values[0]}")
    #     ax.set_title(f"fly {data['fly_id'].values[0]}, R-L: {data['RML_diff'].values[0]}")

    ax.axis("off")


def plot_orientation_fraction(flies, query=None, new_fig=True):
    # TODO maybe shouldn't do processing here...
    if query is not None:
        temp_df = flies.df.query(query).copy()
    else:
        temp_df = flies.copy()

    orientation_fraction_df = pd.DataFrame(
        temp_df.groupby(["genotype", "unique_fly_id"]).apply(
            lambda x: x["orientation"].value_counts() / len(x)
        )
    ).reset_index()

    order = (
        orientation_fraction_df.query('orientation=="up"')
        .sort_values("count", ascending=False)["unique_fly_id"]
        .values.to_list()
    )
    orientation_fraction_df["unique_fly_id"] = pd.Categorical(
        orientation_fraction_df["unique_fly_id"], order, ordered=True
    )
    orientation_fraction_df = orientation_fraction_df.sort_values(
        "unique_fly_id"
    ).reset_index(drop=True)

    if new_fig:
        figsize = [1.5 * ph.size_scale, 1.5 * ph.size_scale]
        plt.figure(1, figsize, dpi=ph.dpi)

    def plot_stacked_bars(df, xticks=False):
        n_flies = len(df["unique_fly_id"].unique())

        # figsize = [n_flies / 10.0 * ph.size_scale, 2 * ph.size_scale]

        ax = plt.gca()

        bottom = np.zeros(n_flies)

        def plot(data):
            orientation = data["orientation"].values[0]
            color = fly_orientation_color_dict[orientation]
            nonlocal bottom
            ax.bar(
                data["unique_fly_id"].values,
                data["count"].values,
                width=1,
                linewidth=0,
                bottom=bottom,
                color=color,
                antialiased=True,
                rasterized=True,
            )
            bottom += data["count"].values

        df.groupby(["orientation"]).apply(plot)

        ax = plt.gca()
        ph.adjust_spines(
            ax,
            ["left", "bottom", "right", "top"],
            pad=0,
            lw=ph.axis_lw,
            ticklen=ph.axis_ticklen,
        )

        ax.set_xlim([-0.5, n_flies - 0.5])
        ax.set_ylim([0, 1])
        ax.set_yticks([0, 0.5, 1])

        if xticks:
            xticks = np.arange(n_flies)
            ax.set_xticks(xticks)
            xticklabels = ["" for i in range(n_flies)]
            xticklabels[::5] = xticks[::5]
            ax.set_xticklabels(xticklabels)
        else:
            ax.set_xticks([])
            ph.add_scalebar(ax, sizex=5, barwidth=0.5, loc="lower center", pad=0.5)

    plot_stacked_bars(orientation_fraction_df)


def plot_heading_trials(
    flies,
    trials_summary_df,
    query,
    stim_duration,
    unwrapped=True,
    ylim=None,
    xlim=None,
    subtitle=None,
):
    if ylim is None:
        ylim = [-500, 500]

    if xlim is None:
        xlim = [-1, 1.5]
    temp_df = flies.df.query(query).copy()
    n_flies = len(temp_df["unique_fly_id"].unique())
    col_wrap = 5
    height = math.ceil(n_flies / col_wrap) * 2

    g = ph.FacetGrid(
        temp_df,
        unit="trial_id",
        col="unique_fly_id",
        col_wrap=col_wrap,
        fig_kws={"figsize": [10, height], "dpi": ph.dpi},
        gridspec_kws={"wspace": 0.5, "hspace": 0.5},
    )

    def plot(data):
        unique_trial_id = data["unique_trial_id"].values[0]
        trial_type = trials_summary_df.query(f"unique_trial_id=='{unique_trial_id}'")[
            "trial_orientation"
        ].values[0]

        # unique_fly_id = data["unique_fly_id"].values[0]
        ax = plt.gca()
        if subtitle is not None:
            ax.set_title(
                f"{subtitle} {data[subtitle].values[0]}",
                fontsize=mpl.rcParams["font.size"] * 0.5,
            )
        color = fly_orientation_color_dict[trial_type]

        t = data["trial_time"].values
        if unwrapped:
            y = np.rad2deg(data["unwrapped_theta"].values)
            zero_idx = np.where(t == 0)[0]
            y = y - y[zero_idx]
            plt.plot(t, y, color=color, alpha=0.3, lw=0.2 * ph.size_scale)
            plt.ylim(ylim)
        else:
            y = np.rad2deg(data["theta"].values)
            ph.circplot(
                t, y, circ="y", color=color, alpha=0.3, lw=0.2 * ph.size_scale, zorder=3
            )
            plt.ylim([-180, 180])
            plt.yticks([-180, 0, 180])
        plt.xlim(xlim)
        ax.set_xticks([-1, 0, 1, 2])

        ax.axvspan(0, stim_duration, facecolor=("pink"), edgecolor="none", zorder=0)

    g.map_dataframe(plot)
    ph.despine_axes(
        g.axes,
        style=["left", "bottom"],
        adjust_spines_kws={"pad": 2.0, "lw": ph.axis_lw, "ticklen": ph.axis_ticklen},
    )


def plot_trial_fly_mean_signal(
    fly_mean_df,
    variable,
    query,
    stim_duration,
    title=None,
    sub_title=None,
    col_wrap=5,
    ylim=None,
    xlim=None,
    figsize=None,
    color_dic=None,
):
    plot_df = fly_mean_df.query(query).query(f'variable=="{variable}"').copy()
    n_flies = len(plot_df["unique_fly_id"].unique())
    if figsize is None:
        figsize = [col_wrap * ph.size_scale, n_flies / (col_wrap * 2) * ph.size_scale]

    if ylim is None:
        if variable == "forw_speed":
            ylim = [-1, 5]
        elif variable == "dtheta":
            ylim = [-200, 200]
        elif variable == "abs_dtheta":
            ylim = [0, 150]

    if xlim is None:
        xlim = [-1, 1.5]

    if color_dic is None:
        color_dic = fly_orientation_color_dict

    g = ph.FacetGrid(
        plot_df,
        unit="trial_orientation",
        col="unique_fly_id",
        col_wrap=col_wrap,
        #                  col='trial_is_up',
        fig_kws={"figsize": figsize, "dpi": ph.dpi},
        gridspec_kws={"wspace": 0.25, "hspace": 0.1},
    )

    def plot(data):
        trial_type = data["trial_orientation"].values[0]

        ax = plt.gca()
        if title is not None:
            title_value = data[title].values[0]
            # ax.set_title(f"{title_value}", fontsize=mpl.rcParams["font.size"] * 0.5)
            ax.set_title(f"{title_value}", fontsize=mpl.rcParams["font.size"])

        if sub_title is not None:
            ax.text(
                0.1,
                0.1,
                f"{data[sub_title].values[0]}",
                fontsize=mpl.rcParams["font.size"] * 0.5,
                transform=plt.gca().transAxes,
            )

        color = color_dic[trial_type]
        t = data["trial_time"].values
        mean = data["mean"].values
        error = data["sem"].values
        if variable in ["dtheta", "abs_dtheta"]:
            mean = np.rad2deg(mean)
            error = np.rad2deg(error)
        plt.plot(t, mean, color=color, lw=0.75 * ph.size_scale)
        ax.fill_between(
            t,
            (mean - error),
            (mean + error),
            facecolor=ph.color_to_facecolor(color),
            edgecolor="none",
        )
        plt.ylim(ylim)
        plt.xlim(xlim)
        ax.set_xticks([-1, 0, 1, 2])
        ax.axhline(y=0, ls=":", color="grey", zorder=1, lw=0.5)
        ax.axvspan(0, stim_duration, facecolor="pink", edgecolor="none", zorder=0)

    g.map_dataframe(plot)
    ph.despine_axes(
        g.axes,
        style=["left"],
        adjust_spines_kws={
            "pad": 2 * ph.size_scale,
            "lw": ph.axis_lw,
            "ticklen": ph.axis_ticklen,
        },
    )
    # ax = g.axes[0, 0]
    # ph.add_scalebar(ax, sizex=1)


def plot_trial_genotype_mean_signal(
    genotype_mean_df,
    query,
    stim_duration,
    unit="trial_orientation",
    col="genotype",
    row=None,
    subtitle=True,
):
    if query is not None:
        plot_df = genotype_mean_df.query(query).copy()
    else:
        plot_df = genotype_mean_df.copy()

    ylim_dict = {"forw_speed": [-1, 5], "dtheta": [-200, 200], "abs_dtheta": [0, 150]}

    figsize = [4 * ph.size_scale, 2 * ph.size_scale]

    g = ph.FacetGrid(
        plot_df,
        unit=unit,
        col=col,
        row=row,
        fig_kws={"figsize": figsize, "dpi": ph.dpi},
        gridspec_kws={"wspace": 0.5, "hspace": 0.5},
    )

    def plot(data):
        genotype = data["genotype"].values[0]
        if unit == "trial_orientation":
            trial_orientation = data["trial_orientation"].values[0]
            color = fly_orientation_color_dict[trial_orientation]
        elif unit == "trial_led_intensity":
            trial_led_intensity = data["trial_led_intensity"].values[0]
            color = plt.cm.Greys((trial_led_intensity / 255.0) + 0.2)
        else:
            color = "k"

        ax = plt.gca()
        if subtitle:
            ax.set_title(
                f"genotype {genotype}", fontsize=mpl.rcParams["font.size"] * 0.5
            )
        t = data["trial_time"].values
        mean = data["mean"].values
        error = data["sem"].values
        variable = data["variable"].values[0]
        if variable in ["dtheta", "abs_dtheta"]:
            mean = np.rad2deg(mean)
            error = np.rad2deg(error)
        plt.plot(t, mean, color=color, lw=1 * ph.size_scale)
        ax.fill_between(
            t,
            (mean - error),
            (mean + error),
            facecolor=ph.color_to_facecolor(color),
            edgecolor="none",
        )
        plt.ylim(ylim_dict[variable])
        plt.xlim([-1, 1.5])
        ax.set_xticks([-1, 0, 1, 2])
        ax.axhline(y=0, ls=":", color="grey", zorder=1, lw=0.5)
        ax.axvspan(0, stim_duration, facecolor="pink", edgecolor="none", zorder=0)

    g.map_dataframe(plot)
    ph.despine_axes(
        g.axes,
        style=["left", "bottom"],
        adjust_spines_kws={
            "pad": 2 * ph.size_scale,
            "lw": ph.axis_lw,
            "ticklen": ph.axis_ticklen,
        },
    )


def plot_meant_turning_during_up_down(trials_summary_df, query):
    # TODO maybe shouldn't do processing here...
    temp_df = (
        trials_summary_df.query(query)
        .copy()
        .groupby(["exp_name", "fly_id", "trial_orientation"])
        .apply(lambda x: np.mean(x["mean_turning_during"]))
        .reset_index()
        .rename({0: "val"}, axis=1)
    )
    temp_df["val"] = np.rad2deg(temp_df["val"])

    temp_df = pd.pivot_table(
        temp_df,
        values=["val"],
        index=["exp_name", "fly_id"],
        columns=["trial_orientation"],
    )

    plt.figure(1, [1, 2], dpi=ph.dpi)
    n = len(temp_df)
    x_vals = np.zeros(n) + np.random.normal(0, scale=0.01, size=n)
    x_vals2 = x_vals + 1
    plt.plot(
        [x_vals, x_vals2],
        [temp_df["val", "up"], temp_df["val", "down"]],
        color="grey",
        lw=0.2,
        zorder=0,
    )

    plt.scatter(
        x_vals, temp_df["val", "up"], s=5, color=fly_orientation_color_dict["up"]
    )

    plt.scatter(
        x_vals2, temp_df["val", "down"], s=5, color=fly_orientation_color_dict["down"]
    )

    ax = plt.gca()
    for i, fly in enumerate(temp_df.index):
        ax.annotate(fly, (x_vals2[i] + 0.1, temp_df["val", "down"][i]), fontsize=2)
    plt.xlim([-0.1, 1.4])

    ph.despine_axes(
        [plt.gca()],
        style=["left"],
        adjust_spines_kws={"pad": 3, "lw": ph.axis_lw, "ticklen": ph.axis_ticklen},
    )

    plt.ylim([-200, 200])


def plot_abs_turning(
    trials_summary_df, signal="mean_turning_during", query=None, ylim=None, order=None
):
    # TODO maybe shouldn't do processing here...
    if query is not None:
        df = trials_summary_df.query(query).copy()
    else:
        df = trials_summary_df.copy()

    label = "abs_" + signal
    df[label] = np.abs(df[signal])

    temp_df = (
        df.groupby(["genotype", "exp_name", "fly_id"])
        .apply(lambda x: np.mean(x[label]))
        .reset_index()
        .rename({0: "val"}, axis=1)
    )
    temp_df["val"] = np.rad2deg(temp_df["val"])

    n_flies = temp_df.groupby(["genotype"]).apply(lambda x: len(x["fly_id"])).values
    n_genotypes = len(temp_df["genotype"].unique())
    if ylim is None:
        ylim = [0, 250]

    plt.figure(1, [n_genotypes * ph.size_scale * 0.25, 1.5 * ph.size_scale], dpi=ph.dpi)
    ph.swarmplot(
        x="genotype",
        y="val",
        data=temp_df,
        order=order,
        jitter=0.1,
        palette=genotype_color_dict,
        scatter_kwargs={"s": 1 * ph.size_scale, "alpha": 0.5, "clip_on": False},
    )

    mean_df = (
        temp_df.groupby(["genotype"])
        .agg(
            mean=("val", np.nanmean),
            sem=("val", lambda x: sc.stats.bootstrap((x,), statistic=np.nanmean)),
        )
        .reset_index()
    )

    # this is a bit silly, should just write a different version of plt.errorbar
    mean_df["low"] = mean_df["mean"] - mean_df.apply(
        lambda x: x["sem"].confidence_interval.low, axis=1
    )

    mean_df["high"] = (
        mean_df.apply(lambda x: x["sem"].confidence_interval.high, axis=1)
        - mean_df["mean"]
    )

    #
    if order is not None:
        xvals = pd.Categorical(mean_df["genotype"].values, order).argsort()
    else:
        xvals = pd.Categorical(mean_df["genotype"].values).argsort()
    e1 = plt.errorbar(
        x=xvals + 0.4,
        y=mean_df["mean"].values,
        yerr=(mean_df["low"].values, mean_df["high"].values),
        ls="none",
        elinewidth=1 * ph.size_scale,
        ecolor="k",
        capsize=1.5 * ph.size_scale,
        capthick=1 * ph.size_scale,
    )
    ax = plt.gca()
    for i, n in enumerate(n_flies):
        ax.annotate(
            n,
            (xvals[i], ylim[1] * 1),
            # xycoords="axes fraction",
            fontsize=mpl.rcParams["font.size"],
            horizontalalignment="center",
            # verticalalignment="center",
        )

    plt.xlim([xvals.min() - 0.5, xvals.max() + 0.5])
    plt.ylim(ylim)
    ph.adjust_spines(plt.gca(), ["left"], pad=2, lw=ph.axis_lw, ticklen=ph.axis_ticklen)


def plot_trajectory_during_stim(
    flies,
    trials_summary_df,
    query=None,
    trial_summary_query=None,
    plot_start=False,
    plot_kws=None,
    zero_xy=False,
    before_wall_hit=False,
    xlim=None,
    ylim=None,
    zero_to_initial_heading=False,
    col_wrap=5,
):
    if query is not None:
        plot_df = flies.df.query(query).copy()
    else:
        plot_df = flies.df.copy()
    if trial_summary_query is not None:
        plot_df = process_data.get_valid_trials(
            plot_df, trial_summary_query, trials_summary_df
        )

    if xlim is None:
        xlim = [-6.5, 6.5]
    if ylim is None:
        ylim = [-6.5, 6.5]

    n_flies = len(plot_df["unique_fly_id"].unique())
    height = math.ceil(n_flies / col_wrap) * 2
    if plot_kws is None:
        plot_kws = {"alpha": 0.3, "lw": 0.5}

    g = ph.FacetGrid(
        plot_df,
        unit="unique_trial_id",
        col="unique_fly_id",
        col_wrap=col_wrap,
        fig_kws={"figsize": [10, height], "dpi": ph.dpi},
        gridspec_kws={"wspace": 0.5, "hspace": 0.5},
    )

    def plot(data):
        unique_trial_id = data["unique_trial_id"].values[0]
        trial_type = trials_summary_df.query(f"unique_trial_id=='{unique_trial_id}'")[
            "trial_orientation"
        ].values[0]

        fly_id = data["fly_id"].values[0]
        ax = plt.gca()
        ax.set_title(f"fly {fly_id},\n exp_name {data['exp_name'].values[0]}")
        color = fly_orientation_color_dict[trial_type]

        t = data["trial_time"].values
        t0_idx = np.where(t == 0)[0][0]
        x = data["x_chamber_mm"].values
        y = data["y_chamber_mm"].values
        if zero_xy:
            x = x - x[t0_idx]
            y = y - y[t0_idx]
        if zero_to_initial_heading:
            intial_heading = data["theta"].values[t0_idx]
            r, theta = fc.cart2polar(x, y)
            theta = fc.wrap(theta - intial_heading - np.pi / 2.0, -np.pi, np.pi)
            x, y = fc.polar2cart(r, theta)

        if before_wall_hit:
            wall_hit_time = trials_summary_df.query(
                f"unique_trial_id=='{unique_trial_id}'"
            )["wall_hit_time"].values[0]
            idx = (data["trial_time"].values < wall_hit_time) & (
                data["led"].values == 1
            )
        else:
            idx = data["led"].values == 1

        # print(wall_hit_time)
        plt.plot(x[idx], y[idx], color=color, **plot_kws)
        if plot_start:
            plt.scatter(x[idx][0], y[idx][0], color="r", alpha=0.3, s=1)

        ax = plt.gca()
        ax.set_aspect("equal")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.axis("off")
        # because OpenCV uses different coordinate convention
        ax.invert_yaxis()

    g.map_dataframe(plot)
    ax = g.axes[-1, 0]
    ph.add_scalebar(ax, sizex=3, barwidth=2, loc="lower center")
    # ax = g.axes[0, 1]
    # ph.add_scalebar(ax, sizex=6, barwidth=2, loc="lower center")


def plot_turning_binned_by_heading(flies, query, ylim=None):
    plot_df = flies.df.query(query).copy()
    n_flies = len(plot_df["unique_fly_id"].unique())
    figsize = [5 * ph.size_scale, n_flies / 5.0 * ph.size_scale]
    if ylim is None:
        ylim = [-30, 30]

    g = ph.FacetGrid(
        flies.df.query(query),
        unit="orientation",
        col="unique_fly_id",
        col_wrap=5,
        fig_kws={"figsize": figsize, "dpi": ph.dpi},
        gridspec_kws={"wspace": 0.1, "hspace": 0.1},
    )

    def plot(data):
        # not sure about orientation
        binned_df = get_binned_df(
            data,
            bin_values={"theta": np.linspace(-np.pi, np.pi, 11)},
            labels=["dtheta"],
            query=None,
            id_vars=None,
            metrics={"mean": np.nanmean, "sem": sc.stats.sem},
            observed=True,
        )

        orientation = data["orientation"].values[0]
        color = fly_orientation_color_dict[orientation]

        x = np.rad2deg(binned_df["theta_bin_center"].values.astype(float))
        y = np.rad2deg(binned_df["mean"].values)
        error = np.rad2deg(binned_df["sem"].values)

        plt.plot(x, y, color=color, lw=1)
        ax = plt.gca()
        ax.set_title(data["unique_fly_id"].values[0], fontsize=2)

        ax.fill_between(
            x,
            (y - error),
            (y + error),
            facecolor=ph.color_to_facecolor(color),
            edgecolor="none",
        )

        plt.ylim(ylim)
        plt.xlim([-180, 180])
        ax.set_xticks([-180, 0, 180])
        ax.axhline(y=0, ls=":", color="grey")

    g.map_dataframe(plot)
    ph.despine_axes(
        g.axes,
        style=["left", "bottom"],
        adjust_spines_kws={"pad": 2.0, "lw": ph.axis_lw, "ticklen": ph.axis_ticklen},
    )


def plot_up_down_heading_hist(flies, query=None):
    if query is not None:
        plot_df = flies.df.query(query).copy()
    else:
        plot_df = flies.df.copy()
    n_flies = len(plot_df["unique_fly_id"].unique())
    figsize = [1 * ph.size_scale, n_flies / 2.5 * ph.size_scale]

    g = ph.FacetGrid(
        plot_df.query('trial_id!=0 & ((orientation=="up")|(orientation=="down"))'),
        #     unit="trial_id",
        row="unique_fly_id",
        col="orientation",
        #     col_wrap=5,
        fig_kws={"figsize": figsize, "dpi": ph.dpi},
        gridspec_kws={"wspace": 0.5, "hspace": 0.5},
    )

    def plot(data):
        # idx = data["led"].values
        thetas = np.rad2deg(data["theta"].values)
        orientation = data["orientation"].values[0]
        color = fly_orientation_color_dict[orientation]
        plt.hist(thetas, bins=np.linspace(-180, 180, 37), color=color, density=True)
        ax = plt.gca()
        ax.set_title(data["unique_fly_id"].values[0], fontsize=2)
        plt.ylim([0, 0.01])
        plt.xlim([-180, 180])
        ax.set_xticks([-180, 0, 180])

    g.map_dataframe(plot)
    ph.despine_axes(
        g.axes,
        style=["left", "bottom"],
        adjust_spines_kws={"pad": 2.0, "lw": ph.axis_lw, "ticklen": ph.axis_ticklen},
    )


def plot_summary_turning_during(
    fly_mean_df_during,
    trials_summary_df,
    same_direction_flies=None,
    label="dtheta",
    flip=False,
    col=True,
    order=None,
    color_dic=None,
    exclude_flies=None,
    figsize=None,
    gridspec_kws=None,
):
    # clean up this mess!

    plot_df = fly_mean_df_during.query(
        f'variable=="{label}" & trial_orientation!="side" & trial_orientation!="undefined" & genotype!="nsybPhiC31_27E08_VT037220_SPARC_D_CsChrimson_reg_food" & genotype!="nsybPhiC31_SS02239_SPARC_D_CsChrimson"'
    ).copy()
    if exclude_flies is not None:
        plot_df = plot_df[~plot_df["unique_fly_id"].isin(exclude_flies)].reset_index()
    plot_df["mean"] = np.rad2deg(plot_df["mean"])
    if flip:
        # used to plot in egocentric coordinates
        plot_df["flip"] = 1
        plot_df.loc[plot_df["trial_orientation"] == "down", "flip"] = -1
        plot_df.loc[plot_df["trial_orientation"] == "vertical2", "flip"] = -1
        plot_df["mean"] = plot_df["mean"] * plot_df["flip"]

    if order is None:
        order = [
            "nsybPhiC31_VT000355_VT037220_SPARC_D_CsChrimson",
            "nsybPhiC31_27E08_VT037220_SPARC_D_CsChrimson",
            "nsybPhiC31_empty_AD_DBD_SPARC_D_CsChrimson",
            "SPARC_D_CsChrimson",
        ]

    if color_dic is None:
        color_dic = fly_orientation_color_dict

    if figsize is None:
        figsize = [3, 1]

    if gridspec_kws is None:
        gridspec_kws = {"wspace": 0, "hspace": 0.5}

    if col:
        g = ph.FacetGrid(
            plot_df,
            fig_kws={"figsize": figsize, "dpi": ph.dpi},
            gridspec_kws=gridspec_kws,
            col="genotype",
            col_order=order,
        )
    else:
        g = ph.FacetGrid(
            plot_df,
            fig_kws={"figsize": figsize, "dpi": ph.dpi},
            gridspec_kws=gridspec_kws,
            row="genotype",
            row_order=order,
        )

    def plot(data):
        print(data["genotype"].unique()[0], len(data["unique_fly_id"].unique()))

        all_xpos, all_ypos = ph.swarmplot(
            x="trial_orientation",
            y="mean",
            data=data,
            jitter=0.05,
            palette=color_dic,
            scatter_kwargs={"s": 5, "linewidth": 0, "alpha": 0.5, "clip_on": False},
            order=None,
            lineplot=True,
            lineplot_kwargs={
                "lw": 0.2,
                "color": "grey",
                "zorder": -1,
                "alpha": 0.5,
                "clip_on": False,
            },
            return_pos=True,
        )

        if same_direction_flies is not None:
            # why query?
            idx = data.query('trial_orientation=="down"')["unique_fly_id"].isin(
                same_direction_flies
            )
            subx = all_xpos[:, ~idx]
            suby = all_ypos[:, ~idx]
            # loops over each observation
            for i in range(subx.shape[1]):
                plt.plot(
                    subx[:, i], suby[:, i], lw=0.2, clip_on=False, zorder=-1, color="k"
                )

        plt.ylim([-200, 200])
        plt.xlim([-0.25, 1.25])
        # plt.axhline(y=0,ls=':',color='k',lw=0.5)


    g.map_dataframe(plot)
    ph.despine_axes(
        g.axes,
        style=["left"],
        adjust_spines_kws={"pad": 0, "lw": ph.axis_lw, "ticklen": ph.axis_ticklen},
    )


def plot_stop_motion(
    flies,
    exp_name="2024_07_08_experiment_01",
    fly_id=4,
    start_frame=False,
    pad=200,
    x_shift=50,
    y_shift=0,
    trial_id=None,
    bg=None,
    scale_bar=False,
):

    exp = flies.exp_dict[exp_name]
    temp_df = flies.df.query(f"exp_name=='{exp_name}' & fly_id=={fly_id}").copy()
    cap = cv2.VideoCapture(exp.paths["video_avi"])

    if bg is None:
        # computes background
        frame_idx = random.sample(range(temp_df["frame_id"].max()), 128)
        bg_frames = []
        for iframe in frame_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, iframe)
            res, frame = cap.read()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bg_frames.append(frame)
        bg = np.median(bg_frames, axis=0).astype(np.uint8)

    if trial_id is not None:
        trial_frames = temp_df.query(f"trial_id=={trial_id} & led==True")[
            "frame_id"
        ].values
        print(trial_frames, "led on frames")
        start_frame = trial_frames[0] - 15  # 0.5 sec before
        end_frame = trial_frames[-1] + 15  # 0.5 sec after
        step = 15
        stim_frames_idx = np.arange(start_frame, end_frame + step, step=step)
        print(stim_frames_idx, "all frames")
    else:
        duration_frames = 100  # 30Hz
        step = 15
        stim_frames_idx = np.arange(
            start_frame, start_frame + duration_frames, step=step
        )

    stim_frames = []
    for iframe in stim_frames_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, iframe)
        res, frame = cap.read()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(frame, bg.astype(np.uint8), dst=frame)
        stim_frames.append(diff)

    max_img = np.max(stim_frames, axis=0)

    plt.figure(1, [2, 2], dpi=300)
    plt.imshow(max_img, plt.cm.Greys, vmax=180)

    x_center = (
        temp_df.query(
            f"exp_name=='{exp_name}' & fly_id=={fly_id} & frame_id=={start_frame}"
        )["x"]
        .values[0]
        .astype(int)
    )
    y_center = (
        temp_df.query(
            f"exp_name=='{exp_name}' & fly_id=={fly_id} & frame_id=={start_frame}"
        )["y"]
        .values[0]
        .astype(int)
    )
    x_center_shift = x_center + x_shift
    y_center_shift = y_center + y_shift

    plt.xlim([x_center_shift - pad, x_center_shift + pad])
    plt.ylim([y_center_shift - pad, y_center_shift + pad])
    ax = plt.gca()
    ax.invert_yaxis()
    ax.axis("off")

    if scale_bar:
        scale_bar_mm = 3
        ph.add_scalebar(ax=plt.gca(), sizex=scale_bar_mm / exp.mm_per_pixel, barwidth=2)


# for right-side up upsidedown imaging
def plot_imaging(
    imaging_fname, behaviour_fname, start=0, end=60, rasterized=True, scalebar=True
):
    imaging_df = pd.read_hdf(imaging_fname)
    behaviour_df = pd.read_hdf(behaviour_fname)

    fig_kws = None
    plot_kws = None
    gridspec_kws = None
    adjust_spines_kws = None

    cmap = plt.cm.Grays
    pb = imaging_df.filter(regex="dfof_col.*").values
    t = imaging_df["timestamps"].values
    t0 = t[0]
    # convert from nanoseconds to seconds & zero to start of imaging
    t = (t - t0) / 1e9
    t_behaviour = behaviour_df["timestamps"].values
    # convert from nanoseconds to seconds & zero to start of imaging
    t_behaviour = (t_behaviour - t0) / 1e9
    heading = behaviour_df["fictrac_heading"].values - np.pi

    phase = imaging_df["phase"].values
    volume_dt = np.mean(np.diff(t))

    if fig_kws is None:
        fig_kws = {"figsize": [4, 0.75], "dpi": 600}

    if plot_kws is None:
        plot_kws = {}

    if gridspec_kws is None:
        gridspec_kws = {
            "width_ratios": [0.99, 0.01],
            "wspace": 0,
            "hspace": 0.2,
        }

    if adjust_spines_kws is None:
        adjust_spines_kws = {}

    plt.figure(1, **fig_kws)
    n_signals = 2

    gs = gridspec.GridSpec(nrows=n_signals, ncols=2, **gridspec_kws)

    ax0 = plt.subplot(gs[0, 0])
    # ax0.invert_yaxis()

    # defines edges for y axis of colormesh
    t_colormesh = t - (volume_dt / 2.0)
    t_colormesh = np.append(t_colormesh, t_colormesh[-1] + volume_dt)

    img = ax0.pcolormesh(
        t_colormesh,
        np.arange(pb.shape[1] + 1),
        np.flip(pb.T, axis=0),
        cmap=cmap,
        rasterized=rasterized,
    )

    vlims = [0, 4]

    img.set_clim(vmin=vlims[0], vmax=vlims[1])

    ph.adjust_spines(ax=ax0, spines=[], pad=1, lw=ph.axis_lw, ticklen=ph.axis_ticklen)

    cbar_ax = plt.subplot(gs[0, 1])
    cbar_ax.axis("off")
    cb_kws = None
    if cb_kws is None:
        cb_kws = dict(
            orientation="vertical",
            fraction=1,
            aspect=5,
            shrink=0.5,
            pad=0,
            anchor=(5, 0),
            use_gridspec=False,
        )

    cb = plt.colorbar(img, ax=cbar_ax, **cb_kws)
    cb.ax.tick_params(size=ph.axis_ticklen / 2.0, width=ph.axis_lw, pad=0.25)
    cb.outline.set_linewidth(ph.axis_lw)
    # cb.outline.set_visible(False)
    cb.set_ticks(vlims)
    cb.set_ticklabels([f"{vlims[0]}", f"≥{vlims[1]}"])

    ax1 = plt.subplot(gs[1, 0], sharex=ax0)
    plt.scatter(
        t,
        phase,
        color="grey",
        s=0.05,
    )

    ph.circplot(t_behaviour, heading, color="k", circ="y", period=2 * np.pi)
    plt.ylim(-np.pi, np.pi)
    plt.xlim([start, end])

    ph.adjust_spines(
        ax=ax1, spines=["left"], pad=1, lw=ph.axis_lw, ticklen=ph.axis_ticklen
    )
    # ax1.set_yticks([-np.pi, 0, np.pi], ["-π", "0", "π"])
    ax1.set_yticks([-np.pi, 0, np.pi], ["180", "0", "180"])

    if scalebar:
        ph.add_scalebar(
            ax1,
            sizex=10,
            barwidth=0.5,
            pad=-1,
            bbox_transform=ax1.transAxes,
            bbox_to_anchor=[0.1, -0.1],
        )

    # ax2 = plt.subplot(gs[2, 0], sharex=ax0)
    # sliding_corr = get_boxcar_corr(heading, phase, fc.circcorr, 10, volume_dt)
    # plt.plot(t, sliding_corr)


# # temp, until I get Stephen's function...
# def get_boxcar_corr(x, y, metric, window_s, sampling_rate):
#     # signal = self.df[label].values
#     inds = np.arange(len(x))
#     half_window_s = window_s / 2.0
#     # bc an integer number of indices is used, the window is not necessarily exact
#     half_window_ind = int(np.round(half_window_s * sampling_rate))
#     start = inds - half_window_ind
#     end = inds + half_window_ind + 1
#     # prevents wrapping, but means that some windows are shorter
#     start[start < 0] = 0
#     end[end > len(x)] = len(x)
#     signal_out = np.zeros(len(x))
#     signal_out[:] = np.nan
#     for i in inds:
#         t0 = start[i]
#         t1 = end[i]
#         signal_out[i] = metric(x[t0:t1], y[t0:t1])
#
#     return signal_out

# def get_get_subsampled_indices(sampling_rate,subsampling_rate,t_behavior)
#     subsampling_step = int(sampling_rate / subsampling_rate)
#     inds = np.arange(t_behavior.size)
#     subsampling_inds = inds[::subsampling_step]
