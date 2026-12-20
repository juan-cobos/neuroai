import typing as tp
from functools import cached_property
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pynwb

from neuralfetch import download
from neuralset.events import study

_S3_BUCKET = "allen-brain-observatory"
_S3_PREFIX = "visual-coding-neuropixels/ecephys-cache"


class Siegle2021Survey(study.Study):
    """Visual Coding Neuropixels: spiking activity across the mouse visual system.

    Allen Brain Observatory survey of single-unit activity recorded simultaneously
    with up to six Neuropixels probes in awake, head-fixed mice passively viewing
    visual stimuli. Probes span visual cortex, visual thalamus, hippocampus and
    midbrain, which the paper uses to reveal a functional hierarchy across areas.

    Experimental Design:
        - Neuropixels recordings (4-6 probes per session, spike-sorted units)
        - 58 mice, one session each
            * Cre lines for optotagging: 30 wt, 12 Sst, 8 Pvalb, 8 Vip
        - Paradigm: passive viewing, with running-wheel behaviour
            * brain_observatory_1.1 (32 sessions): gabors, flashes, drifting and
              static gratings, natural scenes, natural movies, spontaneous
            * functional_connectivity (26 sessions): gabors, flashes, drifting
              gratings, dot motion, natural movies (repeated and shuffled),
              spontaneous

    Notes:
        - Only session NWBs and metadata are downloaded; per-probe LFP files
          (most of the ~795 GiB bucket) are skipped unless INCLUDE_LFP is set.
        - load_units applies the unit QC thresholds (quality, amplitude_cutoff,
          presence_ratio, isi_violations); ~40k of ~137k units pass.
        - Spikes events carry QC-unit firing rates (Hz) in bin_size bins, as an
          mne RawArray read through a SpecialLoader, not raw spike times. The
          10 ms bins resolve single image presentations (250 ms); use the
          extractor's frequency to downsample.
        - Natural scene presentations are also Image events, with the template
          .tiff as filepath and the image index (0-117) as frame; blank
          presentations (frame -1) are only Stimulus events.
    """

    url: tp.ClassVar[str] = (
        "https://allensdk.readthedocs.io/en/latest/visual_coding_neuropixels.html"
    )
    dataset_name: tp.ClassVar[str] = "Visual Coding Neuropixels"
    aliases: tp.ClassVar[tuple[str, ...]] = (
        "Visual Coding Neuropixels",
        "Allen Brain Observatory Neuropixels",
    )
    description: tp.ClassVar[str] = (
        "Allen Brain Observatory Neuropixels survey: spiking from up to six probes "
        "across mouse visual cortex, thalamus and hippocampus in 58 mice viewing "
        "gratings, natural scenes and movies"
    )
    bibtex: tp.ClassVar[str] = """
        @article{Siegle2021,
          author  = {Siegle, Joshua H. and Jia, Xiaoxuan and Durand, S{\'e}verine and others},
          title   = {Survey of spiking in the mouse visual system reveals functional hierarchy},
          journal = {Nature},
          volume  = {592},
          number  = {7852},
          pages   = {86--92},
          year    = {2021},
          doi     = {10.1038/s41586-020-03171-x}
          }
    """
    requirements: tp.ClassVar[tuple[str, ...]] = ("boto3", "botocore", "mne", "pynwb")

    # The full ecephys-cache is ~795 GiB, most of it per-probe LFP NWB files
    # (probe_*_lfp.nwb). The spike data (session_*.nwb) and metadata are much
    # smaller, so LFP is skipped unless explicitly enabled.
    INCLUDE_LFP: tp.ClassVar[bool] = False

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=58,
        num_subjects=58,
        num_events_in_query=76289,
        event_types_in_query={"Spikes", "Stimulus", "Image"},
    )

    amplitude_cutoff: float = 0.1
    presence_ratio: float = 0.95
    isi_violations: float = 0.5
    bin_size: float = 0.01  # seconds; firing rates are sampled at 1 / bin_size Hz

    # Cache for each pynwb
    _loaded_session: str | None = None
    _loaded_pynwb: pynwb.NWBFile | None = None

    def _download(self, overwrite: bool = False) -> None:
        # Mirrors the ecephys-cache prefix into self.path / "download": the
        # top-level metadata CSVs (sessions, probes, channels, units, metrics),
        # the stimulus templates and every session_<id>/ folder.
        download.S3(
            study="visual-coding-neuropixels",
            dset_dir=self.path,
            bucket=_S3_BUCKET,
            prefix=_S3_PREFIX,
            exclude=[] if self.INCLUDE_LFP else ["*_lfp.nwb"],
        ).download(overwrite=overwrite)

    @property
    def _download_path(self) -> Path:
        return self.path / "download"

    @property
    def metadata_path(self) -> Path:
        return self._download_path / "sessions.csv"

    @cached_property
    def metadata(self) -> pd.DataFrame:
        """Load the per-session metadata table for this dataset."""
        if not self.metadata_path.exists():
            raise ValueError(
                f"Metadata for {type(self).__name__} not present. Download first."
            )
        return pd.read_csv(self.metadata_path)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for row in self.metadata.itertuples():
            yield dict(
                subject=str(row.specimen_id),
                session=str(row.id),
                session_type=row.session_type,
                # "Sst-IRES-Cre/wt;Ai32(...)/wt" -> "Sst", "wt/wt" -> "wt"
                cre_line=row.genotype.split("-")[0].split("/")[0],
                sex=row.sex,
                age_in_days=int(row.age_in_days),
            )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        session_id = timeline["session"]
        # bins up to the last spike; passed to the loader so both agree on the length
        spike_times = self._load_nwb(session_id).units["spike_times"].target.data[:]
        n_bins = int(np.ceil(spike_times.max() / self.bin_size))
        loader = study.SpecialLoader(
            method=self._load_firing_rates, timeline=timeline, n_bins=n_bins
        )
        rates = dict(
            type="Spikes",
            filepath=loader.to_json(),
            start=0.0,
            duration=n_bins * self.bin_size,
            frequency=1 / self.bin_size,
            subject=timeline["subject"],
        )
        trials = self.load_trials(session_id)
        # session 754312389 has 2 natural_movie_one frames with stop < start (Allen timing error)
        trials = trials[trials["stop_time"] >= trials["start_time"]]
        stimuli = pd.DataFrame(
            dict(
                type="Stimulus",
                start=trials["start_time"],
                duration=trials["stop_time"] - trials["start_time"],
                description=trials["stimulus_name"],
            )
        )
        # natural scenes also as Image events; frame -1 is a blank screen
        scenes = trials[
            (trials["stimulus_name"] == "natural_scenes") & (trials["frame"] >= 0)
        ]
        templates = self._download_path / "natural_scene_templates"
        images = pd.DataFrame(
            dict(
                type="Image",
                start=scenes["start_time"],
                duration=scenes["stop_time"] - scenes["start_time"],
                filepath=[
                    str(templates / f"natural_scene_{int(f)}.tiff")
                    for f in scenes["frame"]
                ],
                frame=scenes["frame"].astype(int),
            )
        )
        return pd.concat([pd.DataFrame([rates]), stimuli, images], ignore_index=True)

    def _load_firing_rates(
        self, timeline: dict[str, tp.Any], n_bins: int
    ) -> mne.io.RawArray:
        """Firing rates (Hz) of the QC units, in bin_size bins, one channel per unit."""
        units = self.load_units(timeline["session"])
        rates = np.zeros((len(units), n_bins), dtype=np.float32)
        for i, st in enumerate(units["spike_times"]):
            idx = (st / self.bin_size).astype(np.int64)
            rates[i] = np.bincount(idx[(idx >= 0) & (idx < n_bins)], minlength=n_bins)
        rates /= self.bin_size
        info = mne.create_info(
            [f"unit_{uid}" for uid in units.index],
            sfreq=1 / self.bin_size,
            ch_types="misc",
        )
        return mne.io.RawArray(rates, info, verbose=False)

    def _nwb_path(self, session_id: str) -> Path:
        return self._download_path / f"session_{session_id}" / f"session_{session_id}.nwb"

    def _load_nwb(self, session_id: str) -> pynwb.NWBFile:
        """Load the NWB file for session_id."""
        if self._loaded_session != session_id or self._loaded_pynwb is None:
            self._loaded_pynwb = pynwb.read_nwb(self._nwb_path(session_id))
            self._loaded_session = session_id
        return self._loaded_pynwb

    def load_units(self, session_id: str, qc_only: bool = True) -> pd.DataFrame:
        """Load the recorded units (neurons) for session_id, with their peak channel info."""
        nwb = self._load_nwb(session_id)
        # add each unit's peak-channel electrode info; the electrodes' local_index becomes local_index_channel
        units = nwb.units.to_dataframe().merge(
            nwb.electrodes.to_dataframe(),
            left_on="peak_channel_id",
            right_index=True,
            how="left",
            suffixes=("", "_channel"),
        )
        if not qc_only:
            return units
        return units[
            (units["quality"] == "good")
            & (units["amplitude_cutoff"] <= self.amplitude_cutoff)
            & (units["presence_ratio"] >= self.presence_ratio)
            & (units["isi_violations"] <= self.isi_violations)
        ]

    def load_behavior(self, session_id: str) -> dict[str, pd.DataFrame]:
        """Load running-wheel behavioral time series for session_id."""
        running = self._load_nwb(session_id).processing["running"]
        return {
            name: pd.DataFrame({name: ts.data[:]}, index=ts.timestamps[:])
            for name, ts in running.data_interfaces.items()
        }

    def load_trials(self, session_id: str) -> pd.DataFrame:
        """Load all stimulus presentations for session_id in time order, tagged by stimulus_name."""
        intervals = self._load_nwb(session_id).intervals
        return (
            pd.concat(
                [
                    intervals[name].to_dataframe().drop(columns=["tags", "timeseries"])
                    for name in intervals
                    if name.endswith("_presentations")
                ],
                ignore_index=True,
            )
            .sort_values("start_time")
            .reset_index(drop=True)
        )

    def stimulus_types(self, session_id: str) -> list[str]:
        """Return the unique stimulus names presented in session_id."""
        trials = self.load_trials(session_id)
        return trials.stimulus_name.unique().tolist()


if __name__ == "__main__":
    from neuralset.events import etypes

    siegle = Siegle2021Survey(path="/mnt/data/datasets", query="timeline_index < 2")
    timeline = next(siegle.iter_timelines())
    print(timeline)

    session_id = timeline["session"]
    nwb = siegle._load_nwb(session_id)
    units = siegle.load_units(session_id)
    print(units.head())
    print(units.columns)
    # peak-channel coordinates and brain area, one row per unit
    print(units[["peak_channel_id", "x", "y", "z"]].head())
    print(units[["peak_channel_id", "location"]].head())

    events = siegle.run()  # first two sessions, via the query
    rates_event = etypes.Spikes.from_dict(events[events.type == "Spikes"].iloc[0])
    print(rates_event.filepath)
    raw = rates_event.read()  # calls _load_firing_rates through the SpecialLoader
    print(raw)
