"""The pipelines' settings: one section of ``params.yaml`` each, which keyword arguments override.

The file is the record of a run's settings (decision agenda, step 9: DVC tracks it as parameters);
environment variables never change them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PARAMS_FILE = Path(__file__).resolve().parents[3] / "params.yaml"
# The checkout's secrets (API keys), read by the settings that need them; never the shell's
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class ParamsSettings(BaseSettings):
    """A section of ``params.yaml``, named by each subclass's ``yaml_config_section``."""

    model_config = SettingsConfigDict(extra="forbid", frozen=True, yaml_file=PARAMS_FILE)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Keyword arguments first, then the parameters file; no environment variables."""
        return init_settings, YamlConfigSettingsSource(settings_cls)


class CorpusSelection(ParamsSettings):
    """The ``corpus`` section: the fields and decades whose raw cells make up the corpus."""

    model_config = SettingsConfigDict(yaml_config_section="corpus")

    fields: tuple[str, ...] = Field(min_length=1)
    decades: tuple[int, ...] = Field(min_length=1)


class YearlyWord(BaseModel):
    """A word whose usages are counted per year in one field, for the yearly series."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    word: str
    field: str


class ReportGapsSettings(ParamsSettings):
    """The ``report_gaps`` section of ``params.yaml``: floors, n, cap and the yearly words."""

    model_config = SettingsConfigDict(yaml_config_section="report_gaps")

    floor: int = Field(gt=0)
    held_out_floor: int = Field(gt=0)
    n_per_period: int = Field(gt=0)
    candidate_cap: int = Field(gt=0)
    yearly_words: tuple[YearlyWord, ...]


class AuditCorpusSettings(ParamsSettings):
    """The ``audit_corpus`` section of ``params.yaml``: the bar that sizes Track B and the flags.

    Fixed by docs/corpus_audit.md before the audit runs.
    """

    model_config = SettingsConfigDict(yaml_config_section="audit_corpus")

    development_minimum: int = Field(gt=0)
    held_out_minimum: int = Field(gt=0)
    development_to_keep: int = Field(gt=0)
    held_out_to_keep: int = Field(gt=0)
    home_share: float = Field(gt=0, le=1)
    at_home_flag: float = Field(gt=0, le=1)
    abstract_share_flag: float = Field(gt=0, le=1)
    score_threshold: float = Field(gt=0, le=1)


class DetectChangeSettings(ParamsSettings):
    """The ``detect_change`` section of ``params.yaml``: the seed of the comparisons' samples."""

    model_config = SettingsConfigDict(yaml_config_section="detect_change")

    sample_seed: int


class BenchmarkMeasuresSettings(ParamsSettings):
    """The ``benchmark_measures`` section of ``params.yaml``: step I3's draws and statistics.

    ``repeats`` serves the shuffled periods, the small samples and each planted share alike;
    ``planted_usages`` is the size of each artificial period.
    """

    model_config = SettingsConfigDict(yaml_config_section="benchmark_measures")

    seed: int
    level: float = Field(gt=0, lt=1)
    shuffles: int = Field(gt=0)
    bootstrap_resamples: int = Field(gt=0)
    repeats: int = Field(gt=0)
    sample_sizes: list[int] = Field(min_length=1)
    planted_usages: int = Field(gt=0)
    planted_shares: list[float] = Field(min_length=1)
    spread_rises: list[float] = Field(min_length=1)


class EncodeUsagesSettings(ParamsSettings):
    """The ``encode_usages`` section of ``params.yaml``: the encoder and how it is run.

    ``batch_size`` and ``half`` are the encoder's (``XLLexeme``); ``chunk_size`` is the usages
    encoded between two saved parts, the most a stopped run loses.
    """

    model_config = SettingsConfigDict(yaml_config_section="encode_usages")

    encoder: Literal["xl-lexeme"]
    batch_size: int = Field(gt=0)
    half: bool
    chunk_size: int = Field(gt=0)


class DamageSettings(ParamsSettings):
    """The ``junk_gate.damage`` section of ``params.yaml``: the damage detector and its cut."""

    model_config = SettingsConfigDict(yaml_config_section="junk_gate.damage")

    codebook: Path
    model: str
    damaged_share: float = Field(gt=0, le=1)
    keep_alive: str
    chunk_size: int = Field(gt=0)


class DecisionSettings(ParamsSettings):
    """The ``junk_gate.decision`` section of ``params.yaml``: the two models and their cut-offs."""

    model_config = SettingsConfigDict(yaml_config_section="junk_gate.decision")

    codebook: Path
    screen_model: str
    confirm_model: str
    specificity_target: float = Field(gt=0, le=1)
    folds: int = Field(ge=2)
    keep_alive: str
    chunk_size: int = Field(gt=0)
