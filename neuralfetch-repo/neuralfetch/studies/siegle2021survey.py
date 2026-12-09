import typing as tp
from functools import cached_property
from pathlib import Path

import pandas as pd
import pynwb

from neuralfetch import download
from neuralset.events import study

_S3_BUCKET = "allen-brain-observatory"
_S3_PREFIX = "visual-coding-neuropixels/ecephys-cache"


class Siegle2021Survey(study.Study):
    """TODO: Fill dataset description"""

    url: tp.ClassVar[str] = (
        "https://allensdk.readthedocs.io/en/latest/visual_coding_neuropixels.html"
    )
    dataset_name: tp.ClassVar[str] = "Visual Coding Neuropixels"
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
    requirements: tp.ClassVar[tuple[str, ...]] = ("boto3", "botocore", "pynwb")

    # The full ecephys-cache is ~795 GiB, most of it per-probe LFP NWB files
    # (probe_*_lfp.nwb). The spike data (session_*.nwb) and metadata are much
    # smaller, so LFP is skipped unless explicitly enabled.
    INCLUDE_LFP: tp.ClassVar[bool] = False

    # metadata_path: Path = METADATA_PATH / "visual_coding_neuropixels_metadata.csv"
    amplitude_cutoff: float = 0.1
    presence_ratio: float = 0.95
    isi_violations: float = 0.5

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

    @cached_property
    def metadata(self) -> pd.DataFrame:
        """Load the per-session metadata table for this dataset."""
        if not self.metadata_path.exists():
            raise ValueError(
                "Metadata for {__self.__name__} not present. Download first."
            )
        return pd.read_csv(self.metadata_path)

    def iter_timelines(self):
        yield ...

    def _load_nwb(self, session_id: str) -> pynwb.NWBFile:
        """Load the NWB file for session_id."""
        if self._loaded_sessions != session_id or self._loaded_pynwb is None:
            return pynwb.read_nwb(...)  # TODO: find the .zarr file for the session
        return self._loaded_pynwb

    def load_units(self, session_id: str, qc_only: bool = True) -> pd.DataFrame:
        """Load the recorded units (neurons) for session_id."""
        units = self._load_nwb(session_id).units.to_dataframe()
        if not qc_only:
            return units
        return units[
            (units["quality"] == "good")
            & (units["amplitude_cutoff"] <= self.amplitude_cutoff)
            & (units["presence_ratio"] >= self.presence_ratio)
            & (units["isi_violations"] <= self.isi_violations)
            & (units["ecephys_structure_acronym"] != "")
        ]

    def load_behavior(self, session_id: str) -> dict[str, pd.DataFrame]:
        """Load running-wheel behavioral time series for session_id."""
        running = self._load_nwb(session_id).processing["running"]
        return {
            name: pd.DataFrame({name: ts.data[:]}, index=ts.timestamps[:])
            for name, ts in running.data_interfaces.items()
        }

    def load_trials(self, session_id: str) -> pd.DataFrame:
        """Load all stimulus presentation intervals for session_id, tagged by stimulus_type."""
        return self._load_nwb(session_id).trials.to_dataframe()
