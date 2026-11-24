import numpy as np
import pandas as pd
from scipy.stats import mode

import functions as fc


def process_data(exp):
    def get_trial_id(data):
        data["trial_id"] = fc.number_islands(data["led"])
        return data


    exp.df = exp.df.groupby(["fly_id"]).apply(get_trial_id,include_groups=True).reset_index(drop=True)

    def get_theta(data):
        dx = data["pt_0_x"] - data["pt_1_x"]
        dy = data["pt_0_y"] - data["pt_1_y"]
        r, data["theta"] = fc.cart2polar(dx, dy)
        return data


    exp.df = (
        exp.df.groupby(["fly_id"])
        .apply(get_theta, include_groups=True)
        .reset_index(drop=True)
    )

    def get_dtheta(data):
        # there is a better way of doing this, since np.gradient can take spacing
        dt = np.gradient(data["t"])
        data["dtheta"] = fc.circgrad(data["theta"], period=2 * np.pi) / dt
        return data

    exp.df = exp.df.groupby(["fly_id"]).apply(get_dtheta).reset_index(drop=True)

    def get_unwrapped_theta(data):
        data["unwrapped_theta"] = fc.unwrap(data["theta"], period=2 * np.pi)
        return data

    exp.df = (
        exp.df.groupby(["fly_id"]).apply(get_unwrapped_theta).reset_index(drop=True)
    )

    def get_traveling_direction_and_speed(data, exp):
        # TODO double check
        dx = np.gradient(data["x"])
        dy = np.gradient(data["y"])
        data["theta_travelling"] = np.arctan2(dy, dx)
        dt = np.gradient(data["t"])
        pix_speed = np.sqrt(dx**2 + dy**2) / dt
        data["forw_speed"] = (
            pix_speed
            * np.cos(data["theta"] - data["theta_travelling"])
            * exp.mm_per_pixel
        )
        return data

    exp.df = (
        exp.df.groupby(["fly_id"])
        .apply(lambda x: get_traveling_direction_and_speed(x, exp))
        .reset_index(drop=True)
    )

    def get_ego(df, n_pts=4):
        # rotate and zero pts to make egocentric
        # n_pts is hardcoded atm
        for i_pt in range(n_pts):
            temp_x, temp_y = fc.rotate(
                origin=(df["x"], df["y"]),
                point=(df[f"pt_{i_pt}_x"], df[f"pt_{i_pt}_y"]),
                angle=-df["theta"],
            )
            df[f"ego_pt_{i_pt}_x"] = temp_x - df["x"]
            df[f"ego_pt_{i_pt}_y"] = temp_y - df["y"]
        return df

    exp.df = get_ego(exp.df)

    def get_orientation(data):
        diff = data["ego_pt_2_y"] - data["ego_pt_3_y"]
        abs_diff = np.abs(diff)
        orientation = np.zeros(len(diff))
        orientation[:] = np.nan
        orientation = pd.Categorical(orientation, ["up", "down", "undefined"])
        orientation = orientation.fillna("undefined")
        orientation[(diff > 0) & (abs_diff > 7)] = "down"
        orientation[(diff < 0) & (abs_diff > 7)] = "up"
        data["orientation"] = orientation
        return data

    exp.df = exp.df.groupby(["fly_id"]).apply(get_orientation).reset_index(drop=True)

    def get_fly_chamber_pos(data, exp):
        fly_id = data["fly_id"].values[0]
        chamber_fly_id = str(exp.fly_id_to_plate_fly_id_dict[fly_id])
        center_x = (
            (
                exp.arena_dict[chamber_fly_id]["pt2"][0]
                - exp.arena_dict[chamber_fly_id]["pt1"][0]
            )
            / 2.0
        ) + exp.arena_dict[chamber_fly_id]["pt1"][0]
        center_y = (
            (
                exp.arena_dict[chamber_fly_id]["pt2"][1]
                - exp.arena_dict[chamber_fly_id]["pt1"][1]
            )
            / 2.0
        ) + exp.arena_dict[chamber_fly_id]["pt1"][1]
        # chamber_center = [center_x, center_y]
        data["x_chamber_mm"] = (data["x"] - center_x) * exp.mm_per_pixel
        data["y_chamber_mm"] = (data["y"] - center_y) * exp.mm_per_pixel
        return data

    exp.df = (
        exp.df.groupby(["fly_id"])
        .apply(lambda x: get_fly_chamber_pos(x, exp))
        .reset_index(drop=True)
    )

    return exp


# TODO decide whether get_trials() and get_trial_summary() use with Experiment or Flies object?
# Consider making a Trials object?
def get_trials(exp_df):
    """Gets stimulation trials. Adds the following columns to Experiment.df:
    - trial_id
    - unique_trial_id
    - trial_time

    Parameters
    ----------
    exp_df : pandas.DataFrame
        Experiment.df

    Returns
    -------
    pandas.DataFrame
    """

    def get_trial_id(data):
        data["trial_id"] = fc.number_islands(data["led"])
        return data

    exp_df = exp_df.groupby(["fly_id"]).apply(get_trial_id).reset_index(drop=True)

    def get_start_end(data):
        t = data["t"].values
        start = np.min(t)
        end = np.max(t)
        # start = t[0]
        # end = t[-1]
        return pd.Series({"start": start, "end": end})

    start_end_df = pd.DataFrame(
        exp_df.query("trial_id!=0")
        .groupby(["trial_id"], as_index=False)
        .apply(get_start_end)
    )

    # # below can test whether stim durations are all the same
    # stim_duration = start_end_df["end"] - start_end_df["start"]
    # frame_period = np.mean(np.diff(exp_df.query("fly_id==0")["t"]))
    # print(stim_duration.min(), stim_duration.max())
    # print(frame_period, "frame_period")
    #
    # if ((stim_duration.min() < (1 - frame_period))) | (
    #     stim_duration.max() > (1 + frame_period)
    # ):
    #     print("stimulation duration not all the same")

    # extends trial_id to timepoints +/- pad_s
    # note that it assumes that each fly has the same timepoints (which should be the case)
    pad_s = np.round(np.mean(np.diff(start_end_df["start"]) / 2.0))
    for irow, row in start_end_df.iterrows():
        trial_id = row["trial_id"]
        start = row["start"] - pad_s
        end = row["end"] + pad_s
        exp_df.loc[(exp_df["t"] >= start) & (exp_df["t"] <= end), "trial_id"] = trial_id
        exp_df.loc[(exp_df["t"] >= start) & (exp_df["t"] <= end), "start"] = start
        # exp_df.loc[(exp_df["t"] >= start) & (exp_df["t"] <= end), "end"] = end

    exp_df["unique_trial_id"] = (
        exp_df["exp_name"].astype(str)
        + "_"
        + exp_df["fly_id"].astype(str)
        + "_"
        + exp_df["trial_id"].astype(str)
    )
    exp_df["unique_trial_id"] = exp_df["unique_trial_id"].astype("category")

    # add trial_time column to exp_df
    sampling_period = np.round(np.mean(np.diff(exp_df.query(f"fly_id=={np.unique(exp_df['fly_id'])[0]}")["t"])), 5)

    def get_trial_time(data):
        if data["trial_id"].values[0] != 0:
            t0 = data["start"].values[0] + pad_s
            idx = np.where(data["t"].values == t0)[0]
            trial_time = (np.arange(len(data.index)) * sampling_period) - pad_s
            # round bc of float imprecision
            trial_time = np.round(trial_time - trial_time[idx], 5)
            data["trial_time"] = trial_time
        else:
            data["trial_time"] = np.nan
        return data

    exp_df = exp_df.groupby(["fly_id", "trial_id"], as_index=False).apply(
        get_trial_time
    )
    exp_df = exp_df.droplevel(0).sort_index()
    exp_df = exp_df.drop(["start"], axis=1)
    return exp_df


def get_trial_summary(flies):
    """Create a summary dataframe where each row is a unique trial.
    Summary statistics for each trial (e.g., mean turning velocity during stim) are added as columns

    Parameters
    ----------
    exp_df : pandas.DataFrame
        Experiment.df or Flies.df

    Returns
    -------
    pandas.DataFrame
    """
    df = flies.df.copy().query("trial_id!=0")

    trials_summary_df = df.filter(
        [
            "genotype",
            "unique_fly_id",
            "exp_name",
            "fly_id",
            "trial_id",
            "unique_trial_id",
        ]
    ).drop_duplicates("unique_trial_id")

    # this function needs to be updated if there are different led intensities within an experiment
    # def get_led_intensity(data, flies):
    #     exp_name = data["exp_name"].values[0]
    #     led_intensities = flies.exp_dict[exp_name].led_intensities
    #     led_intensities = led_intensities[led_intensities != 0]
    #     if len(led_intensities) > 1:
    #         print("led_intensities are not all the same")
    #         led_intensity = np.nan
    #     else:
    #         led_intensity = led_intensities[0]
    #     return led_intensity
    def get_led_intensity(data):
        idx = data["led"].values
        intensities = data["led_intensity"].values[idx].tolist()
        intensity = max(set(intensities), key=intensities.count)
        return intensity

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_led_intensity)
        .reset_index(name="trial_led_intensity"),
    )

    def get_trial_orientation(data):
        idx = data["led"].values == True
        orientations = data["orientation"].values[idx].tolist()

        if len(set(orientations)) == 1:
            return orientations[0]
        else:
            # trials where fly switched orientation during stimulation period are excluded
            return np.nan

        # alternative: trial is classified based on fly's most frequent orientation during the stimulation
        # return max(set(orientations), key=orientations.count)

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_trial_orientation)
        .reset_index(name="trial_orientation"),
    )

    def get_mean_turning_before(data):
        idx = (data["trial_time"].values < 0) & (data["trial_time"].values >= -1)
        return np.mean(data["dtheta"].values[idx])

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_mean_turning_before)
        .reset_index(name="mean_turning_before"),
    )

    def get_mean_forw_speed_before(data):
        idx = (data["trial_time"].values < 0) & (data["trial_time"].values >= -1)
        return np.mean(data["forw_speed"].values[idx])

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_mean_forw_speed_before)
        .reset_index(name="mean_forw_speed_before"),
    )

    def get_mean_turning_during(data):
        idx = data["led"].values == True
        return np.mean(data["dtheta"].values[idx])

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_mean_turning_during)
        .reset_index(name="mean_turning_during"),
    )

    def get_mean_theta_during(data):
        idx = data["led"].values == True
        thetas = data["theta"].values
        return fc.circmean(thetas[idx], cmin=-np.pi, cmax=np.pi)

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_mean_theta_during)
        .reset_index(name="mean_theta_during"),
    )

    def get_mean_vector_during(data):
        idx = data["led"].values == True
        thetas = data["theta"].values[idx]
        x, y = fc.polar2cart(np.ones(len(thetas)), thetas)
        r, _ = fc.cart2polar(x.mean(), y.mean())
        return r

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_mean_vector_during)
        .reset_index(name="mean_vector_during"),
    )

    def get_mean_theta_before(data):
        idx = (data["led"].values == False) & (data["trial_time"].values < 0)
        thetas = data["theta"].values
        return fc.circmean(thetas[idx], cmin=-np.pi, cmax=np.pi)

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_mean_theta_before)
        .reset_index(name="mean_theta_before"),
    )

    def get_mean_theta_after(data):
        idx = (data["led"].values == False) & (data["trial_time"].values > 0)
        thetas = data["theta"].values
        return fc.circmean(thetas[idx], cmin=-np.pi, cmax=np.pi)

    trials_summary_df = trials_summary_df.merge(
        df.groupby(["unique_trial_id"], observed=True)
        .apply(get_mean_theta_after)
        .reset_index(name="mean_theta_after"),
    )

    # def get_start_xy(data):
    #     idx = np.where(data["trial_time"] == 0)[0][0]
    #     start_x = data["x_chamber_mm"].values[idx]
    #     start_y = data["y_chamber_mm"].values[idx]
    #     return start_x, start_y
    #
    # trials_summary_df = trials_summary_df.merge(
    #     df.groupby(["unique_trial_id"], observed=True)
    #     .apply(get_start_xy)
    #     .reset_index(name="start_xy"),
    # )
    # trials_summary_df["start_x"] = trials_summary_df.apply(
    #     lambda x: x["start_xy"][0], axis=1
    # )
    # trials_summary_df["start_y"] = trials_summary_df.apply(
    #     lambda x: x["start_xy"][1], axis=1
    # )
    # trials_summary_df.drop("start_xy", axis=1, inplace=True)

    # Not 100% sure this works, test!
    # def get_wall_hit(data):
    #     # returns timepoint of first wall hit (i.e., within 1 mm from wall) during stim, if not wall hit,
    #     # time will be end of stim (could make it to be first wall hit after start of stim, even if )
    #     pad = 0.5
    #     chamber_half_size = 5
    #
    #     x = data["x_chamber_mm"].values
    #     y = data["y_chamber_mm"].values
    #     out_of_bounds_idx = (
    #         (x > (chamber_half_size - pad))
    #         | (x < (-chamber_half_size + pad))
    #         | (y < (-chamber_half_size + pad))
    #         | (y > (chamber_half_size - pad))
    #     )
    #     wall_idx = np.argwhere(out_of_bounds_idx & data["led"].values)
    #     if len(wall_idx) > 0:
    #         first_wall_hit_idx = wall_idx[0][0]
    #     #         print(wall_hit_time)
    #     else:
    #         first_wall_hit_idx = -1
    #     wall_hit_time = data["trial_time"].values[first_wall_hit_idx]
    #     #     print(wall_hit_time)
    #
    #     return wall_hit_time
    #
    # trials_summary_df = trials_summary_df.merge(
    #     df.groupby(["unique_trial_id"], observed=True)
    #     .apply(get_wall_hit)
    #     .reset_index(name="wall_hit_time"),
    # )

    return trials_summary_df


def get_valid_trials(df, query, trials_summary_df):
    sub_df = df.copy()
    valid_trials = trials_summary_df.query(query)["unique_trial_id"]
    sub_df = sub_df[sub_df["unique_trial_id"].isin(valid_trials)]
    return sub_df
