import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import glob
import json
from scipy import io
import mat73
import sys
from tqdm import tqdm
import os
import itertools
from pathlib import Path

import functions as fc
import process_data


class Flies(object):
    """Class for handling multiple Experiment objects

    Parameters
    ----------
    parent_dir : string
        parent folder
    dates : list
        list of dates e.g. ['2024_05_17','2024_05_18']
    """

    def __init__(self, parent_dir, recs, exp_kwargs=None):
        self.parent_dir = parent_dir
        self.recs = recs
        if exp_kwargs is None:
            exp_kwargs = {}
        self.exp_dict = {}

        exp_dirs = [
            glob.glob(self.parent_dir + os.sep + rec + os.sep) for rec in self.recs
        ]
        exp_dirs = list(itertools.chain(*exp_dirs))

        all_exps_df = []
        # self.all_folders = []
        with tqdm(total=len(exp_dirs)) as pbar:
            for exp_dir in exp_dirs:
                exp = Experiment(exp_dir, **exp_kwargs)
                exp = process_data.process_data(exp)
                exp.df = process_data.get_trials(exp.df)
                all_exps_df.append(exp.df)
                exp_name = exp.df["exp_name"].values[0]
                del exp.df
                self.exp_dict[exp_name] = exp
                pbar.update(1)

        self.df = fc.concatenate_df(all_exps_df, ignore_index=True)

        # change so that you don't have to create str first?
        self.df["unique_fly_id"] = (
            self.df["exp_name"].astype(str) + "_" + self.df["fly_id"].astype(str)
        )
        self.df["unique_fly_id"] = self.df["unique_fly_id"].astype("category")


class Experiment(object):
    """Class for handling a single experiment (i.e., video)

     Parameters
    ----------
    parent_dir : string
        parent folder containing:
            - video file and video timestamps csv
            - csv file of fly position tracking
            - LED csv file
            - APT tracking .trk file
            - .json metadata
    """

    def __init__(
        self,
        parent_dir,
        n_chambers=25,
        chamber_size_mm=13,
        export_h5=False,
        load_h5=False,
    ):
        print(f"loading {Path(*Path(parent_dir).parts[-2:])}")
        self.parent_dir = parent_dir
        self.n_chambers = n_chambers
        self.chamber_size_mm = chamber_size_mm
        self.exp_name = "_".join(self.parent_dir.split(os.sep)[-3:-1])

        self.paths = {
            "tracker_csv": None,
            "led_csv": None,
            "video_csv": None,
            "video_avi": None,
            "arena_dict_json": None,
            "trk": None,
            "plate_to_genotype_json": None,
        }
        self.get_paths()
        if self.paths["plate_to_genotype_json"] is not None:
            self.plate_to_genotype_dict = self.get_plate_to_genotype_dict()
        self.arena_dict = self.get_arena_dict()
        self.fly_id_to_plate_fly_id_dict = self.get_fly_id_to_plate_fly_id_dict()
        if self.n_chambers == 25:
            self.fly_to_plate_dict = {
                0: "A",
                1: "A",
                2: "A",
                3: "A",
                4: "A",
                5: "B",
                6: "B",
                7: "B",
                8: "B",
                9: "B",
                10: "C",
                11: "C",
                12: "C",
                13: "C",
                14: "C",
                15: "D",
                16: "D",
                17: "D",
                18: "D",
                19: "D",
                20: "E",
                21: "E",
                22: "E",
                23: "E",
                24: "E",
            }
        self.mm_per_pixel = self.get_mm_per_pixel(self.chamber_size_mm)
        self.led_intensities = self.get_intensities()
        if load_h5:
            self.df = self.load_h5(self.paths["h5_data"])
        else:
            self.df = self.create_df()
            if export_h5:
                self.export()

    def get_paths(self):
        # fly tracking data csv
        self.paths["tracker_csv"] = glob.glob(
            self.parent_dir + "*behavior_camera_video_tracked.csv"
        )[0]
        # buckpuck led csv
        self.paths["led_csv"] = glob.glob(
            self.parent_dir + "*universal_data_logger_led_intensities.csv"
        )[0]
        # video timestamps csv
        self.paths["video_csv"] = glob.glob(
            self.parent_dir + "*behavior_camera_timestamps.csv"
        )[0]
        # video filename
        try:
            self.paths["video_avi"] = glob.glob(
                self.parent_dir + "*behavior_camera_video_undist.avi"
            )[0]
        except:
            print("No video found")
            self.paths["video_avi"] = None

        # APT tracking data filename
        self.paths["trk"] = glob.glob(self.parent_dir + "*.trk")[0]
        # plate to genotype map
        try:
            self.paths["plate_to_genotype_json"] = glob.glob(
                self.parent_dir + "*plate_to_genotype_map.json"
            )[0]
        except:
            print("No plate_to_genotype_map found")
            self.paths["plate_to_genotype_json"] = None

        self.paths["arena_dict_json"] = glob.glob(self.parent_dir + "*arena_dict.json")[
            0
        ]

        self.paths["h5_data"] = f"{self.parent_dir}data.h5"

    def create_df(self):
        # loads files and creates dataframe
        # load bowltracker fly data
        tracker_df = pd.read_csv(self.paths["tracker_csv"])
        tracker_df = tracker_df.rename({"t": "trx_frame"}, axis=1).drop(
            "Unnamed: 0", axis=1
        )
        # theta
        tracker_df.drop("theta", axis=1, inplace=True)
        # load led data
        led_df = pd.read_csv(self.paths["led_csv"])

        # load video timestamp data
        video_df = pd.read_csv(self.paths["video_csv"])
        video_df["trx_frame"] = video_df.index

        # print(
        #     f'{1-(len(video_df["frame_id"])-1)/video_df["frame_id"].max()} % of frames dropped'
        # )

        # creates dataframe
        df = pd.merge(tracker_df, video_df, how="left")
        df.drop(["trx_frame", "a", "b"], axis=1, inplace=True)

        # downsample led signal to video frame rate and binarize
        f = interp1d(
            led_df["timestamp"], led_df["led_intensities_0_red"], bounds_error=False
        )
        df["led_intensity"] = f(df["timestamp"])
        df["led"] = df["led_intensity"] > 0

        # add experiment time in seconds
        df.insert(1, "t", df["timestamp"] - df["timestamp"].min())
        df["t"] = df["t"] / (1000000000.0)
        df.drop("timestamp", axis=1, inplace=True)

        df = df.rename({"id": "fly_id"}, axis=1)

        # load APT tracked points and filter warning
        import logging
        logger = logging.getLogger()
        old_level = logger.level
        logger.setLevel(logging.ERROR)
        try:
            trk_dict = mat73.loadmat(self.paths["trk"])
        finally:
            logger.setLevel(old_level)



        # # TODO REMOVE, added bc one rec (2024_05_19/experiment_02), APT was missing 2 pts for last fly
        # # here I append zeros, but technically not sure which 2 pts are missing!
        # n_timepoints = [
        #     np.shape(trk_dict["pTrk"][i])[-1] for i in range(len(trk_dict["pTrk"]))
        # ]
        # for i, n in enumerate(n_timepoints):
        #     if n < n_timepoints[0]:
        #         trk_dict["pTrk"][i] = np.append(
        #             trk_dict["pTrk"][i],
        #             np.zeros(
        #                 [
        #                     np.shape(trk_dict["pTrk"][i])[0],
        #                     np.shape(trk_dict["pTrk"][i])[1],
        #                     n_timepoints[0] - n,
        #                 ]
        #             ),
        #             axis=-1,
        #         )
        #         trk_dict["pTrkConf"][i] = np.append(
        #             trk_dict["pTrkConf"][i],
        #             np.zeros(
        #                 [
        #                     np.shape(trk_dict["pTrkConf"][i])[0],
        #                     n_timepoints[0] - n,
        #                 ]
        #             ),
        #             axis=-1,
        #         )
        #


        pTrk = np.array(trk_dict["pTrk"])
        pTrkConf = np.array(trk_dict["pTrkConf"])
        # numpoints x numdimensions x numframe x numtargets
        # e.g. point 2, x pos, frame 10, targert 6 -> (2, 0, 10, 6)
        n_pts = np.shape(pTrk)[1]
        # n_dim==np.shape(trk)[1] # should always be 2
        # n_frames = np.shape(pTrk)[2]
        # n_targets = np.shape(pTrk)[3]

        for fly_id in df["fly_id"].unique():
            mask = df["fly_id"] == fly_id
            for i_pt in range(n_pts):
                df.loc[mask, f"pt_{i_pt}_x"] = pTrk[fly_id, i_pt, 0, :]
                df.loc[mask, f"pt_{i_pt}_y"] = pTrk[fly_id, i_pt, 1, :]
                df.loc[mask, f"pt_{i_pt}_conf"] = pTrkConf[fly_id, i_pt, :]

        # adds genotype label to each fly
        if self.paths["plate_to_genotype_json"] is not None:
            # In the arena dictionary, flies are numbered according to their chamber ("plate_fly_id"), such that
            # these numbers don't need to be consecutive if there was a fly missing in one of the chambers.
            # However, the id number saved by the tracker, and used for "fly_id", numbers flies consecutively.
            df["plate_fly_id"] = df["fly_id"].map(self.fly_id_to_plate_fly_id_dict)
            df.insert(
                0,
                "genotype",
                df["plate_fly_id"]
                .map(self.fly_to_plate_dict)
                .map(self.plate_to_genotype_dict),
                # .astype("category"),
            )

            valid_genotypes = [
                "nsybPhiC31_VT000355_VT037220_SPARC_D_CsChrimson",
                "SPARC_D_CsChrimson",
                "nsybPhiC31_27E08_VT037220_SPARC_D_CsChrimson",
                "nsybPhiC31_empty_AD_DBD_SPARC_D_CsChrimson",
            ]

            df = df[df["genotype"].isin(valid_genotypes)].reset_index(drop=True)

            # df.drop(
            #     df[
            #         df["genotype"].isin(
            #             [
            #                 "nsybPhiC31_27E08_VT037220_SPARC_D_CsChrimson_reg_food",
            #                 "nsybPhiC31_SS02239_SPARC_D_CsChrimson",
            #             ]
            #         )
            #     ].index,
            #     inplace=True,
            # )

            df["genotype"] = df["genotype"].astype("category")

            df.drop("plate_fly_id", axis=1, inplace=True)

        else:
            df.insert(0, "genotype", np.nan)

        df.insert(1, "exp_name", self.exp_name)
        df["exp_name"] = df["exp_name"].astype("category")
        return df

    def get_arena_dict(self):
        arena_dict_json_file = open(self.paths["arena_dict_json"])
        arena_dict = json.load(arena_dict_json_file)
        return arena_dict

    def get_plate_to_genotype_dict(self):
        plate_to_genotype_json_file = open(self.paths["plate_to_genotype_json"])
        plate_to_genotype_dict = json.load(plate_to_genotype_json_file)
        return plate_to_genotype_dict

    def get_fly_id_to_plate_fly_id_dict(self):
        return dict(
            zip(
                range(len(self.arena_dict)),
                [int(key) for key in self.arena_dict.keys()],
            )
        )

    def get_mm_per_pixel(self, chamber_size_mm):
        pix_widths = [
            item["pt2"][1] - item["pt1"][1] for key, item in self.arena_dict.items()
        ]
        if pix_widths.count(pix_widths[0]) == len(pix_widths):
            mm_per_pixel = chamber_size_mm / pix_widths[0]
        else:
            print("Chambrers are not all the same size")
            mm_per_pixel = np.nan
        return mm_per_pixel

    def get_intensities(self):
        # a bit silly to read twice...
        led_df = pd.read_csv(self.paths["led_csv"])
        return led_df["led_intensities_0_red"].unique()

    def export(self):
        """
        Saves Experiment.df as hd5 and paths as json?
        """
        self.df.to_hdf(self.paths["h5_data"], key="df", mode="a", format="table")

    def reload(self):
        """
        Maybe this function can recreate Experiment object just with hd5 and json?
        """
        pass




import logging

class Math37WarningFilter(logging.Filter):
    def filter(self, record):
        return not (
                record.name == "root"
                and "Can only load MATLAB .mat file" in record.getMessage()
        )

# Apply the filter to all existing root logging handlers
root_logger = logging.getLogger()

for handler in root_logger.handlers:
    handler.addFilter(Math37WarningFilter())