#!/usr/bin/env python
# vi: syntax=python sw=4 ts=4 sts=4
"""
This file is auto-generated; do not hand-edit it.
"""

from __future__ import annotations

import contextlib
import logging
import textwrap
from typing import (
    Any,
    ClassVar,
    Literal,
    cast,
)

import numpy as np
import pydantic
from pydantic import Field
from pytao import Tao
from rich.pretty import pretty_repr
from typing_extensions import Self

# TODO: this code is partly duplicated with TaoSettableModel; refactor
logger = logging.getLogger(__name__)


def _check_equality(obj1: Any, obj2: Any) -> bool:
    """
    Check equality of `obj1` and `obj2`.`

    Parameters
    ----------
    obj1 : Any
    obj2 : Any

    Returns
    -------
    bool
    """
    # TODO: borrowed from lume-genesis; put this in a reusable spot
    if not isinstance(obj1, type(obj2)):
        return False

    if isinstance(obj1, pydantic.BaseModel):
        return all(
            _check_equality(
                getattr(obj1, attr),
                getattr(obj2, attr),
            )
            for attr, fld in obj1.model_fields.items()
            if not fld.exclude
        )

    if isinstance(obj1, dict):
        if set(obj1) != set(obj2):
            return False

        return all(
            _check_equality(
                obj1[key],
                obj2[key],
            )
            for key in obj1
        )

    if isinstance(obj1, (list, tuple)):
        if len(obj1) != len(obj2):
            return False
        return all(
            _check_equality(obj1_value, obj2_value) for obj1_value, obj2_value in zip(obj1, obj2)
        )

    if isinstance(obj1, np.ndarray):
        if not obj1.shape and not obj2.shape:
            return True
        return np.allclose(obj1, obj2)

    if isinstance(obj1, float):
        return np.allclose(obj1, obj2)

    return bool(obj1 == obj2)


class TaoAttributesModel(
    pydantic.BaseModel,
    validate_assignment=True,
    validate_by_name=True,  # Alias or attribute name for validation is OK
    extra="allow",
):
    """
    A helper base class which allows for creating/updating an instance with Tao objects.
    """

    # The `Tao.cmd_attr` command to query this information.
    _tao_command_attr_: ClassVar[str]
    # Default arguments to pass to `Tao.cmd_attr(**default_args)`
    _tao_command_default_args_: ClassVar[dict[str, Any]] = {"which": "model"}
    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()

    command_args: dict[str, int | float | str] = pydantic.Field(
        default_factory=dict,
        frozen=True,
        description="Arguments used for the pytao command to generate this structure",
        repr=False,
    )

    def query(self, tao: Tao) -> Self:
        """Query Tao again to generate a new instance of this model."""
        if "ele_id" not in self.command_args:
            raise ValueError(
                f"This class instance does not have an associated 'ele_id'.  Did you create it using "
                f"{type(self).__name__}.from_tao(tao, ele_id=...)?"
            )

        return self.from_tao(tao, **self.command_args)

    @classmethod
    def from_tao(cls: type[Self], tao: Tao, ele_id: str, **kwargs) -> Self:
        """
        Create this structure by querying Tao for its current values.

        Parameters
        ----------
        tao : Tao
        **kwargs :
            Keyword arguments to pass to the relevant ``tao`` command.
        """
        cmd_kwargs = dict(cls._tao_command_default_args_)
        cmd_kwargs["ele_id"] = ele_id
        cmd_kwargs.update(**kwargs)

        key = generalattributes_to_key[cls]
        data: dict[str, Any] = tao.ele_gen_attribs(**cmd_kwargs)
        return cls(command_args=cmd_kwargs, key=key, **data)

    def __eq__(self, other) -> bool:
        return _check_equality(self, other)

    def __repr__(self):
        return pretty_repr(self)

    @property
    def settable_fields(self) -> list[str]:
        """Names of all 'settable' (modifiable) fields."""
        return [
            attr
            for attr, field_info in self.model_fields.items()
            if not field_info.frozen and attr not in {"key"}
        ]

    @property
    def set_commands(self) -> list[str]:
        """
        Get all Tao 'set' commands to apply this configuration.

        Returns
        -------
        list of str
        """
        return self.get_set_commands(tao=None)

    @property
    def _all_attributes_to_set(self):
        for attr in self.settable_fields:
            value = getattr(self, attr)

            if attr in self._tao_skip_if_0_ and value == 0:
                continue

            if np.isscalar(value):
                yield attr, None, value
            else:
                for index, val in enumerate(value):
                    yield attr, index, val

    def _get_changed_attributes(self, tao: Tao):
        current = self.query(tao)

        cmds = []
        for attr, index, value in self._all_attributes_to_set:
            current_value = getattr(current, attr)
            new_value = getattr(self, attr)
            if index is not None:
                new_value = new_value[index]
                current_value = current_value[index]

            if not _check_equality(current_value, new_value):
                yield attr, index, value

        return cmds

    def get_set_commands(self, tao: Tao | None = None) -> list[str]:
        """
        Generate a list of set commands to apply this configuration to `tao`.

        Parameters
        ----------
        tao : Tao or None, optional
            An instance of the Tao class.
            If provided, only differing
            configuration parameters will be included in the list of set
            commands.
            If `None`, all attributes to be set will be used.

        Returns
        -------
        cmds : list of str
        """
        cmds = []

        try:
            ele_id = self.command_args["ele_id"]
        except KeyError:
            raise ValueError(
                f"This class instance does not have an associated 'ele_id'.  Did you create it using "
                f"{type(self).__name__}.from_tao(tao, ele_id=...)?"
            )

        if tao is not None:
            attrs = self._get_changed_attributes(tao)
        else:
            attrs = self._all_attributes_to_set

        for attr, index, value in attrs:
            value = getattr(self, attr)

            if attr in self._tao_skip_if_0_ and value == 0:
                continue

            fld = self.model_fields[attr]
            name = fld.serialization_alias or attr
            if index is None:
                cmds.append(f"set element {ele_id} {name} = {value}")
            else:
                cmds.append(f"set element {ele_id} {name}({index + 1}) = {value}")

        return cmds

    def set(
        self,
        tao: Tao,
        *,
        allow_errors: bool = False,
        only_changed: bool = False,
        suppress_plotting: bool = True,
        suppress_lattice_calc: bool = True,
        log: str = "DEBUG",
    ) -> bool:
        """
        Apply this configuration to Tao.

        Parameters
        ----------
        allow_errors : bool, default=False
            Allow individual commands to raise errors.
        only_changed : bool, default=False
            Only apply changes that differ from the current configuration in Tao.
        suppress_plotting : bool, default=True
            Suppress any plotting updates during the commands.
        suppress_lattice_calc : bool, default=True
            Suppress lattice calculations during the commands.
        log : str, default="DEBUG"
            The log level to use during the configuration application.

        Returns
        -------
        success : bool
            Returns True if the configuration was applied without errors.
        """
        cmds = self.get_set_commands(tao=tao if only_changed else None)
        if not cmds:
            return True

        success = True

        tao_global = cast(dict[str, Any], tao.tao_global())
        plot_on = tao_global["plot_on"]
        lat_calc_on = tao_global["lattice_calc_on"]

        if suppress_plotting and plot_on:
            tao.cmd("set global plot_on = F")
        if suppress_lattice_calc and lat_calc_on:
            tao.cmd("set global lattice_calc_on = F")

        log_level: int = getattr(logging, log.upper())

        try:
            for cmd in self.get_set_commands(tao=tao if only_changed else None):
                try:
                    logger.log(log_level, f"Tao> {cmd}")
                    for line in tao.cmd(cmd):
                        logger.log(log_level, f"{line}")
                except Exception as ex:
                    if not allow_errors:
                        raise
                    success = False
                    reason = textwrap.indent(str(ex), "  ")
                    logger.error(f"{cmd!r} failed with:\n{reason}")
        finally:
            if suppress_plotting and plot_on:
                tao.cmd("set global plot_on = T")
            if suppress_lattice_calc and lat_calc_on:
                tao.cmd("set global lattice_calc_on = T")

        return success

    @contextlib.contextmanager
    def set_context(self, tao: Tao):
        """
        Apply this configuration to Tao **only** for the given ``with`` block.

        Examples
        --------

        Set an initial value for a parameter:

        >>> new_state.param = 1
        >>> new_state.set()

        Then temporarily set it to another value, just for the `with` block:

        >>> new_state.param = 3
        >>> with new_state.set_context(tao):
        ...     assert new_state.query(tao).param == 3

        After the ``with`` block, ``param`` will be reset to its previous
        value:

        >>> assert new_state.query(tao).param == 1
        """
        pre_state = self.query(tao)
        for cmd in self.set_commands:
            tao.cmd(cmd)
        yield pre_state
        pre_state.set(tao)


class AB_multipoleAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 1`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    e_tot : float
    field_master : bool
    L : float
    lord_status : str
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    slave_status : str
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["AB_multipole"]  # = "AB_multipole"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class AC_KickerAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 2`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    interpolation : str
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    phi0_multipass : float
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    t_offset : float
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["AC_Kicker"]  # = "AC_Kicker"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    interpolation: str = Field(default="", alias="INTERPOLATION", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    phi0_multipass: float = Field(default=0.0, alias="PHI0_MULTIPASS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    t_offset: float = Field(default=0.0, alias="T_OFFSET", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class BeamBeamAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 5`, for example.

    Attributes
    ----------
    alpha_a_strong : float
    alpha_b_strong : float
    aperture_at : str
    aperture_type : str
    bbi_constant : float
    beta_a_strong : float
    beta_b_strong : float
    bs_field : float
    charge : float
    cmat_11 : float
    cmat_12 : float
    cmat_21 : float
    cmat_22 : float
    crab_tilt : float
    crab_x1 : float
    crab_x2 : float
    crab_x3 : float
    crab_x4 : float
    crab_x5 : float
    crossing_time : float
    delta_ref_time : float
    e_tot : float
    e_tot_strong : float
    ks : float
    L : float
    lord_status : str
    n_particle : float
    n_slice : int
    offset_moves_aperture : bool
    p0c : float
    pc_strong : float
    ref_time_start : float
    repetition_frequency : float
    s_twiss_ref : float
    sig_x : float
    sig_y : float
    sig_z : float
    slave_status : str
    species_strong : str
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["BeamBeam"]  # = "BeamBeam"

    alpha_a_strong: float = Field(default=0.0, alias="ALPHA_A_STRONG", frozen=True)
    alpha_b_strong: float = Field(default=0.0, alias="ALPHA_B_STRONG", frozen=True)
    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bbi_constant: float = Field(default=0.0, alias="BBI_CONSTANT", frozen=True)
    beta_a_strong: float = Field(default=0.0, alias="BETA_A_STRONG", frozen=True)
    beta_b_strong: float = Field(default=0.0, alias="BETA_B_STRONG", frozen=True)
    bs_field: float = Field(default=0.0, alias="BS_FIELD", frozen=True)
    charge: float = Field(default=0.0, alias="CHARGE", frozen=True)
    cmat_11: float = Field(default=0.0, alias="CMAT_11", frozen=True)
    cmat_12: float = Field(default=0.0, alias="CMAT_12", frozen=True)
    cmat_21: float = Field(default=0.0, alias="CMAT_21", frozen=True)
    cmat_22: float = Field(default=0.0, alias="CMAT_22", frozen=True)
    crab_tilt: float = Field(default=0.0, alias="CRAB_TILT", frozen=True)
    crab_x1: float = Field(default=0.0, alias="CRAB_X1", frozen=True)
    crab_x2: float = Field(default=0.0, alias="CRAB_X2", frozen=True)
    crab_x3: float = Field(default=0.0, alias="CRAB_X3", frozen=True)
    crab_x4: float = Field(default=0.0, alias="CRAB_X4", frozen=True)
    crab_x5: float = Field(default=0.0, alias="CRAB_X5", frozen=True)
    crossing_time: float = Field(default=0.0, alias="CROSSING_TIME", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    e_tot_strong: float = Field(default=0.0, alias="E_TOT_STRONG", frozen=True)
    ks: float = Field(default=0.0, alias="KS", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_particle: float = Field(default=0.0, alias="N_PARTICLE", frozen=True)
    n_slice: int = Field(default=0, alias="N_SLICE", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    pc_strong: float = Field(default=0.0, alias="PC_STRONG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    repetition_frequency: float = Field(default=0.0, alias="REPETITION_FREQUENCY", frozen=True)
    s_twiss_ref: float = Field(default=0.0, alias="S_TWISS_REF", frozen=True)
    sig_x: float = Field(default=0.0, alias="SIG_X", frozen=True)
    sig_y: float = Field(default=0.0, alias="SIG_Y", frozen=True)
    sig_z: float = Field(default=0.0, alias="SIG_Z", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    species_strong: str = Field(default="", alias="SPECIES_STRONG", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class Beginning_EleAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 0`, for example.

    Attributes
    ----------
    alpha_a_stored : float
    alpha_b_stored : float
    beta_a_stored : float
    beta_b_stored : float
    cmat_11 : float
    cmat_11_stored : float
    cmat_12 : float
    cmat_12_stored : float
    cmat_21 : float
    cmat_21_stored : float
    cmat_22 : float
    cmat_22_stored : float
    dalpha_dpz_a_stored : float
    dalpha_dpz_b_stored : float
    dbeta_dpz_a_stored : float
    dbeta_dpz_b_stored : float
    deta_dpz_x_stored : float
    deta_dpz_y_stored : float
    detap_dpz_x_stored : float
    detap_dpz_y_stored : float
    e_tot : float
    e_tot_start : float
    eta_x_stored : float
    eta_y_stored : float
    etap_x_stored : float
    etap_y_stored : float
    inherit_from_fork : bool
    lord_status : str
    mode_flip : bool
    mode_flip_stored : bool
    p0c : float
    p0c_start : float
    phi_a_stored : float
    phi_b_stored : float
    px_stored : float
    py_stored : float
    pz_stored : float
    slave_status : str
    spin_dn_dpz_x : float
    spin_dn_dpz_y : float
    spin_dn_dpz_z : float
    spin_x_stored : float
    spin_y_stored : float
    spin_z_stored : float
    units : dict[str, str]
        Per-attribute unit information.
    x_stored : float
    y_stored : float
    z_stored : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Beginning_Ele"]  # = "Beginning_Ele"

    alpha_a_stored: float = Field(default=0.0, alias="ALPHA_A_STORED", frozen=True)
    alpha_b_stored: float = Field(default=0.0, alias="ALPHA_B_STORED", frozen=True)
    beta_a_stored: float = Field(default=0.0, alias="BETA_A_STORED", frozen=True)
    beta_b_stored: float = Field(default=0.0, alias="BETA_B_STORED", frozen=True)
    cmat_11: float = Field(default=0.0, alias="CMAT_11", frozen=True)
    cmat_11_stored: float = Field(default=0.0, alias="CMAT_11_STORED", frozen=True)
    cmat_12: float = Field(default=0.0, alias="CMAT_12", frozen=True)
    cmat_12_stored: float = Field(default=0.0, alias="CMAT_12_STORED", frozen=True)
    cmat_21: float = Field(default=0.0, alias="CMAT_21", frozen=True)
    cmat_21_stored: float = Field(default=0.0, alias="CMAT_21_STORED", frozen=True)
    cmat_22: float = Field(default=0.0, alias="CMAT_22", frozen=True)
    cmat_22_stored: float = Field(default=0.0, alias="CMAT_22_STORED", frozen=True)
    dalpha_dpz_a_stored: float = Field(default=0.0, alias="DALPHA_DPZ_A_STORED", frozen=True)
    dalpha_dpz_b_stored: float = Field(default=0.0, alias="DALPHA_DPZ_B_STORED", frozen=True)
    dbeta_dpz_a_stored: float = Field(default=0.0, alias="DBETA_DPZ_A_STORED", frozen=True)
    dbeta_dpz_b_stored: float = Field(default=0.0, alias="DBETA_DPZ_B_STORED", frozen=True)
    deta_dpz_x_stored: float = Field(default=0.0, alias="DETA_DPZ_X_STORED", frozen=True)
    deta_dpz_y_stored: float = Field(default=0.0, alias="DETA_DPZ_Y_STORED", frozen=True)
    detap_dpz_x_stored: float = Field(default=0.0, alias="DETAP_DPZ_X_STORED", frozen=True)
    detap_dpz_y_stored: float = Field(default=0.0, alias="DETAP_DPZ_Y_STORED", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    e_tot_start: float = Field(default=0.0, alias="E_TOT_START", frozen=True)
    eta_x_stored: float = Field(default=0.0, alias="ETA_X_STORED", frozen=True)
    eta_y_stored: float = Field(default=0.0, alias="ETA_Y_STORED", frozen=True)
    etap_x_stored: float = Field(default=0.0, alias="ETAP_X_STORED", frozen=True)
    etap_y_stored: float = Field(default=0.0, alias="ETAP_Y_STORED", frozen=True)
    inherit_from_fork: bool = Field(default=False, alias="INHERIT_FROM_FORK", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    mode_flip: bool = Field(default=False, alias="MODE_FLIP", frozen=True)
    mode_flip_stored: bool = Field(default=False, alias="MODE_FLIP_STORED", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    p0c_start: float = Field(default=0.0, alias="P0C_START", frozen=True)
    phi_a_stored: float = Field(default=0.0, alias="PHI_A_STORED", frozen=True)
    phi_b_stored: float = Field(default=0.0, alias="PHI_B_STORED", frozen=True)
    px_stored: float = Field(default=0.0, alias="PX_STORED", frozen=True)
    py_stored: float = Field(default=0.0, alias="PY_STORED", frozen=True)
    pz_stored: float = Field(default=0.0, alias="PZ_STORED", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_dn_dpz_x: float = Field(default=0.0, alias="SPIN_DN_DPZ_X", frozen=True)
    spin_dn_dpz_y: float = Field(default=0.0, alias="SPIN_DN_DPZ_Y", frozen=True)
    spin_dn_dpz_z: float = Field(default=0.0, alias="SPIN_DN_DPZ_Z", frozen=True)
    spin_x_stored: float = Field(default=0.0, alias="SPIN_X_STORED", frozen=True)
    spin_y_stored: float = Field(default=0.0, alias="SPIN_Y_STORED", frozen=True)
    spin_z_stored: float = Field(default=0.0, alias="SPIN_Z_STORED", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x_stored: float = Field(default=0.0, alias="X_STORED", frozen=True)
    y_stored: float = Field(default=0.0, alias="Y_STORED", frozen=True)
    z_stored: float = Field(default=0.0, alias="Z_STORED", frozen=True)


class Crab_CavityAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 6`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    gradient : float
    harmon : float
    harmon_master : bool
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    n_rf_steps : int
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    phi0 : float
    phi0_multipass : float
    ref_time_start : float
    rf_frequency : float
    rf_wavelength : float
    slave_status : str
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    voltage : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Crab_Cavity"]  # = "Crab_Cavity"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    gradient: float = Field(default=0.0, alias="GRADIENT", frozen=True)
    harmon: float = Field(default=0.0, alias="HARMON", frozen=True)
    harmon_master: bool = Field(default=False, alias="HARMON_MASTER", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_rf_steps: int = Field(default=0, alias="N_RF_STEPS", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    phi0: float = Field(default=0.0, alias="PHI0", frozen=True)
    phi0_multipass: float = Field(default=0.0, alias="PHI0_MULTIPASS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    rf_frequency: float = Field(default=0.0, alias="RF_FREQUENCY", frozen=True)
    rf_wavelength: float = Field(default=0.0, alias="RF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    voltage: float = Field(default=0.0, alias="VOLTAGE", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class CrystalAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 2`, for example.

    Attributes
    ----------
    alpha_angle : float
    aperture_at : str
    aperture_type : str
    b_param : float
    bragg_angle : float
    bragg_angle_in : float
    bragg_angle_out : float
    d_spacing : float
    darwin_width_pi : float
    darwin_width_sigma : float
    dbragg_angle_de : float
    delta_ref_time : float
    e_tot : float
    graze_angle_in : float
    graze_angle_out : float
    is_mosaic : bool
    L : float
    lord_status : str
    mosaic_angle_rms_in_plane : float
    mosaic_angle_rms_out_plane : float
    mosaic_diffraction_num : int
    mosaic_thickness : float
    offset_moves_aperture : bool
    p0c : float
    pendellosung_period_pi : float
    pendellosung_period_sigma : float
    psi_angle : float
    ref_cap_gamma : float
    ref_orbit_follows : str
    ref_tilt : float
    ref_tilt_tot : float
    ref_time_start : float
    ref_wavelength : float
    slave_status : str
    thickness : float
    tilt : float
    tilt_corr : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    use_reflectivity_table : bool
    v_unitcell : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Crystal"]  # = "Crystal"

    alpha_angle: float = Field(default=0.0, alias="ALPHA_ANGLE", frozen=True)
    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    b_param: float = Field(default=0.0, alias="B_PARAM", frozen=True)
    bragg_angle: float = Field(default=0.0, alias="BRAGG_ANGLE", frozen=True)
    bragg_angle_in: float = Field(default=0.0, alias="BRAGG_ANGLE_IN", frozen=True)
    bragg_angle_out: float = Field(default=0.0, alias="BRAGG_ANGLE_OUT", frozen=True)
    d_spacing: float = Field(default=0.0, alias="D_SPACING", frozen=True)
    darwin_width_pi: float = Field(default=0.0, alias="DARWIN_WIDTH_PI", frozen=True)
    darwin_width_sigma: float = Field(default=0.0, alias="DARWIN_WIDTH_SIGMA", frozen=True)
    dbragg_angle_de: float = Field(default=0.0, alias="DBRAGG_ANGLE_DE", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    graze_angle_in: float = Field(default=0.0, alias="GRAZE_ANGLE_IN", frozen=True)
    graze_angle_out: float = Field(default=0.0, alias="GRAZE_ANGLE_OUT", frozen=True)
    is_mosaic: bool = Field(default=False, alias="IS_MOSAIC", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    mosaic_angle_rms_in_plane: float = Field(
        default=0.0, alias="MOSAIC_ANGLE_RMS_IN_PLANE", frozen=True
    )
    mosaic_angle_rms_out_plane: float = Field(
        default=0.0, alias="MOSAIC_ANGLE_RMS_OUT_PLANE", frozen=True
    )
    mosaic_diffraction_num: int = Field(default=0, alias="MOSAIC_DIFFRACTION_NUM", frozen=True)
    mosaic_thickness: float = Field(default=0.0, alias="MOSAIC_THICKNESS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    pendellosung_period_pi: float = Field(default=0.0, alias="PENDELLOSUNG_PERIOD_PI", frozen=True)
    pendellosung_period_sigma: float = Field(
        default=0.0, alias="PENDELLOSUNG_PERIOD_SIGMA", frozen=True
    )
    psi_angle: float = Field(default=0.0, alias="PSI_ANGLE", frozen=True)
    ref_cap_gamma: float = Field(default=0.0, alias="REF_CAP_GAMMA", frozen=True)
    ref_orbit_follows: str = Field(default="", alias="REF_ORBIT_FOLLOWS", frozen=True)
    ref_tilt: float = Field(default=0.0, alias="REF_TILT", frozen=True)
    ref_tilt_tot: float = Field(default=0.0, alias="REF_TILT_TOT", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    ref_wavelength: float = Field(default=0.0, alias="REF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    thickness: float = Field(default=0.0, alias="THICKNESS", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_corr: float = Field(default=0.0, alias="TILT_CORR", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    use_reflectivity_table: bool = Field(default=False, alias="USE_REFLECTIVITY_TABLE", frozen=True)
    v_unitcell: float = Field(default=0.0, alias="V_UNITCELL", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class DetectorAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 2`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    crunch : float
    crunch_calib : float
    de_eta_meas : float
    delta_ref_time : float
    e_tot : float
    L : float
    lord_status : str
    n_sample : float
    noise : float
    offset_moves_aperture : bool
    osc_amplitude : float
    p0c : float
    ref_time_start : float
    slave_status : str
    tilt : float
    tilt_calib : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_dispersion_calib : float
    x_dispersion_err : float
    x_gain_calib : float
    x_gain_err : float
    x_offset : float
    x_offset_calib : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_dispersion_calib : float
    y_dispersion_err : float
    y_gain_calib : float
    y_gain_err : float
    y_offset : float
    y_offset_calib : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Detector"]  # = "Detector"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    crunch: float = Field(default=0.0, alias="CRUNCH", frozen=True)
    crunch_calib: float = Field(default=0.0, alias="CRUNCH_CALIB", frozen=True)
    de_eta_meas: float = Field(default=0.0, alias="DE_ETA_MEAS", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_sample: float = Field(default=0.0, alias="N_SAMPLE", frozen=True)
    noise: float = Field(default=0.0, alias="NOISE", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    osc_amplitude: float = Field(default=0.0, alias="OSC_AMPLITUDE", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_calib: float = Field(default=0.0, alias="TILT_CALIB", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_dispersion_calib: float = Field(default=0.0, alias="X_DISPERSION_CALIB", frozen=True)
    x_dispersion_err: float = Field(default=0.0, alias="X_DISPERSION_ERR", frozen=True)
    x_gain_calib: float = Field(default=0.0, alias="X_GAIN_CALIB", frozen=True)
    x_gain_err: float = Field(default=0.0, alias="X_GAIN_ERR", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_calib: float = Field(default=0.0, alias="X_OFFSET_CALIB", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_dispersion_calib: float = Field(default=0.0, alias="Y_DISPERSION_CALIB", frozen=True)
    y_dispersion_err: float = Field(default=0.0, alias="Y_DISPERSION_ERR", frozen=True)
    y_gain_calib: float = Field(default=0.0, alias="Y_GAIN_CALIB", frozen=True)
    y_gain_err: float = Field(default=0.0, alias="Y_GAIN_ERR", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_calib: float = Field(default=0.0, alias="Y_OFFSET_CALIB", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class DriftAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 7`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    slave_status : str
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Drift"]  # = "Drift"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class E_GunAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 1`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    autoscale_amplitude : bool
    autoscale_phase : bool
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    dt_max : float
    e_tot : float
    emit_fraction : float
    field_autoscale : float
    fringe_at : str
    fringe_type : str
    gradient : float
    gradient_err : float
    gradient_tot : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    phi0 : float
    phi0_autoscale : float
    phi0_err : float
    ref_time_start : float
    rf_frequency : float
    rf_wavelength : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    voltage : float
    voltage_err : float
    voltage_tot : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["E_Gun"]  # = "E_Gun"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    autoscale_amplitude: bool = Field(default=False, alias="AUTOSCALE_AMPLITUDE", frozen=True)
    autoscale_phase: bool = Field(default=False, alias="AUTOSCALE_PHASE", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    dt_max: float = Field(default=0.0, alias="DT_MAX", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    emit_fraction: float = Field(default=0.0, alias="EMIT_FRACTION", frozen=True)
    field_autoscale: float = Field(default=0.0, alias="FIELD_AUTOSCALE", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    gradient: float = Field(default=0.0, alias="GRADIENT", frozen=True)
    gradient_err: float = Field(default=0.0, alias="GRADIENT_ERR", frozen=True)
    gradient_tot: float = Field(default=0.0, alias="GRADIENT_TOT", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    phi0: float = Field(default=0.0, alias="PHI0", frozen=True)
    phi0_autoscale: float = Field(default=0.0, alias="PHI0_AUTOSCALE", frozen=True)
    phi0_err: float = Field(default=0.0, alias="PHI0_ERR", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    rf_frequency: float = Field(default=0.0, alias="RF_FREQUENCY", frozen=True)
    rf_wavelength: float = Field(default=0.0, alias="RF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    voltage: float = Field(default=0.0, alias="VOLTAGE", frozen=True)
    voltage_err: float = Field(default=0.0, alias="VOLTAGE_ERR", frozen=True)
    voltage_tot: float = Field(default=0.0, alias="VOLTAGE_TOT", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class ECollimatorAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 8`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    px_aperture_center : float
    px_aperture_width2 : float
    py_aperture_center : float
    py_aperture_width2 : float
    pz_aperture_center : float
    pz_aperture_width2 : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_aperture_center : float
    z_aperture_width2 : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["ECollimator"]  # = "ECollimator"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    px_aperture_center: float = Field(default=0.0, alias="PX_APERTURE_CENTER", frozen=True)
    px_aperture_width2: float = Field(default=0.0, alias="PX_APERTURE_WIDTH2", frozen=True)
    py_aperture_center: float = Field(default=0.0, alias="PY_APERTURE_CENTER", frozen=True)
    py_aperture_width2: float = Field(default=0.0, alias="PY_APERTURE_WIDTH2", frozen=True)
    pz_aperture_center: float = Field(default=0.0, alias="PZ_APERTURE_CENTER", frozen=True)
    pz_aperture_width2: float = Field(default=0.0, alias="PZ_APERTURE_WIDTH2", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_aperture_center: float = Field(default=0.0, alias="Z_APERTURE_CENTER", frozen=True)
    z_aperture_width2: float = Field(default=0.0, alias="Z_APERTURE_WIDTH2", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class ELSeparatorAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 9`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_field : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    gap : float
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    voltage : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["ELSeparator"]  # = "ELSeparator"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_field: float = Field(default=0.0, alias="E_FIELD", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    gap: float = Field(default=0.0, alias="GAP", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    voltage: float = Field(default=0.0, alias="VOLTAGE", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class EM_FieldAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 11`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    autoscale_amplitude : bool
    autoscale_phase : bool
    constant_ref_energy : bool
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    e_tot_start : float
    field_autoscale : float
    fringe_at : str
    fringe_type : str
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    p0c_start : float
    phi0 : float
    phi0_autoscale : float
    phi0_err : float
    polarity : float
    ptc_canonical_coords : bool
    ref_time_start : float
    rf_frequency : float
    rf_wavelength : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["EM_Field"]  # = "EM_Field"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    autoscale_amplitude: bool = Field(default=False, alias="AUTOSCALE_AMPLITUDE", frozen=True)
    autoscale_phase: bool = Field(default=False, alias="AUTOSCALE_PHASE", frozen=True)
    constant_ref_energy: bool = Field(default=False, alias="CONSTANT_REF_ENERGY", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    e_tot_start: float = Field(default=0.0, alias="E_TOT_START", frozen=True)
    field_autoscale: float = Field(default=0.0, alias="FIELD_AUTOSCALE", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    p0c_start: float = Field(default=0.0, alias="P0C_START", frozen=True)
    phi0: float = Field(default=0.0, alias="PHI0", frozen=True)
    phi0_autoscale: float = Field(default=0.0, alias="PHI0_AUTOSCALE", frozen=True)
    phi0_err: float = Field(default=0.0, alias="PHI0_ERR", frozen=True)
    polarity: float = Field(default=0.0, alias="POLARITY", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    rf_frequency: float = Field(default=0.0, alias="RF_FREQUENCY", frozen=True)
    rf_wavelength: float = Field(default=0.0, alias="RF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class FiducialAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 13`, for example.

    Attributes
    ----------
    delta_ref_time : float
    dphi_origin : float
    dpsi_origin : float
    dtheta_origin : float
    dx_origin : float
    dy_origin : float
    dz_origin : float
    e_tot : float
    L : float
    lord_status : str
    origin_ele_ref_pt : str
    p0c : float
    ref_time_start : float
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Fiducial"]  # = "Fiducial"

    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    dphi_origin: float = Field(default=0.0, alias="DPHI_ORIGIN", frozen=True)
    dpsi_origin: float = Field(default=0.0, alias="DPSI_ORIGIN", frozen=True)
    dtheta_origin: float = Field(default=0.0, alias="DTHETA_ORIGIN", frozen=True)
    dx_origin: float = Field(default=0.0, alias="DX_ORIGIN", frozen=True)
    dy_origin: float = Field(default=0.0, alias="DY_ORIGIN", frozen=True)
    dz_origin: float = Field(default=0.0, alias="DZ_ORIGIN", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    origin_ele_ref_pt: str = Field(default="", alias="ORIGIN_ELE_REF_PT", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )


class Floor_ShiftAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 14`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    downstream_ele_dir : int
    e_tot : float
    L : float
    lord_status : str
    offset_moves_aperture : bool
    origin_ele_ref_pt : str
    p0c : float
    ref_time_start : float
    slave_status : str
    tilt : float
    units : dict[str, str]
        Per-attribute unit information.
    upstream_ele_dir : int
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_pitch : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_pitch : float
    z_offset : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Floor_Shift"]  # = "Floor_Shift"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    downstream_ele_dir: int = Field(default=0, alias="DOWNSTREAM_ELE_DIR", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    origin_ele_ref_pt: str = Field(default="", alias="ORIGIN_ELE_REF_PT", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    upstream_ele_dir: int = Field(default=0, alias="UPSTREAM_ELE_DIR", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)


class ForkAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 2`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    direction : int
    e_tot : float
    ix_to_branch : int
    ix_to_element : int
    L : float
    lord_status : str
    new_branch : bool
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    y1_limit : float
    y2_limit : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Fork"]  # = "Fork"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    direction: int = Field(default=0, alias="DIRECTION", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    ix_to_branch: int = Field(default=0, alias="IX_TO_BRANCH", frozen=True)
    ix_to_element: int = Field(default=0, alias="IX_TO_ELEMENT", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    new_branch: bool = Field(default=False, alias="NEW_BRANCH", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)


class GirderAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 24`, for example.

    Attributes
    ----------
    dphi_origin : float
    dpsi_origin : float
    dtheta_origin : float
    dx_origin : float
    dy_origin : float
    dz_origin : float
    L : float
    lord_status : str
    origin_ele_ref_pt : str
    ref_tilt : float
    ref_tilt_tot : float
    slave_status : str
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Girder"]  # = "Girder"

    dphi_origin: float = Field(default=0.0, alias="DPHI_ORIGIN", frozen=True)
    dpsi_origin: float = Field(default=0.0, alias="DPSI_ORIGIN", frozen=True)
    dtheta_origin: float = Field(default=0.0, alias="DTHETA_ORIGIN", frozen=True)
    dx_origin: float = Field(default=0.0, alias="DX_ORIGIN", frozen=True)
    dy_origin: float = Field(default=0.0, alias="DY_ORIGIN", frozen=True)
    dz_origin: float = Field(default=0.0, alias="DZ_ORIGIN", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    origin_ele_ref_pt: str = Field(default="", alias="ORIGIN_ELE_REF_PT", frozen=True)
    ref_tilt: float = Field(default=0.0, alias="REF_TILT", frozen=True)
    ref_tilt_tot: float = Field(default=0.0, alias="REF_TILT_TOT", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class GKickerAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 15`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    e_tot : float
    lord_status : str
    offset_moves_aperture : bool
    p0c : float
    px_kick : float
    py_kick : float
    pz_kick : float
    ref_time_start : float
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_kick : float
    y1_limit : float
    y2_limit : float
    y_kick : float
    z_kick : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["GKicker"]  # = "GKicker"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    px_kick: float = Field(default=0.0, alias="PX_KICK", frozen=True)
    py_kick: float = Field(default=0.0, alias="PY_KICK", frozen=True)
    pz_kick: float = Field(default=0.0, alias="PZ_KICK", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_kick: float = Field(default=0.0, alias="X_KICK", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_kick: float = Field(default=0.0, alias="Y_KICK", frozen=True)
    z_kick: float = Field(default=0.0, alias="Z_KICK", frozen=True)


class GroupAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 17`, for example.

    Attributes
    ----------
    gang : bool
    interpolation : str
    lord_status : str
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Group"]  # = "Group"

    gang: bool = Field(default=False, alias="GANG", frozen=True)
    interpolation: str = Field(default="", alias="INTERPOLATION", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )


class HKickerAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 16`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_kick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    integrator_order : int
    kick : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["HKicker"]  # = "HKicker"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_kick: float = Field(default=0.0, alias="BL_KICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    kick: float = Field(default=0.0, alias="KICK", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class InstrumentAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 17`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    crunch : float
    crunch_calib : float
    csr_ds_step : float
    de_eta_meas : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    n_sample : float
    noise : float
    num_steps : int
    offset_moves_aperture : bool
    osc_amplitude : float
    p0c : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_calib : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_dispersion_calib : float
    x_dispersion_err : float
    x_gain_calib : float
    x_gain_err : float
    x_offset : float
    x_offset_calib : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_dispersion_calib : float
    y_dispersion_err : float
    y_gain_calib : float
    y_gain_err : float
    y_offset : float
    y_offset_calib : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Instrument"]  # = "Instrument"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    crunch: float = Field(default=0.0, alias="CRUNCH", frozen=True)
    crunch_calib: float = Field(default=0.0, alias="CRUNCH_CALIB", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    de_eta_meas: float = Field(default=0.0, alias="DE_ETA_MEAS", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_sample: float = Field(default=0.0, alias="N_SAMPLE", frozen=True)
    noise: float = Field(default=0.0, alias="NOISE", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    osc_amplitude: float = Field(default=0.0, alias="OSC_AMPLITUDE", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_calib: float = Field(default=0.0, alias="TILT_CALIB", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_dispersion_calib: float = Field(default=0.0, alias="X_DISPERSION_CALIB", frozen=True)
    x_dispersion_err: float = Field(default=0.0, alias="X_DISPERSION_ERR", frozen=True)
    x_gain_calib: float = Field(default=0.0, alias="X_GAIN_CALIB", frozen=True)
    x_gain_err: float = Field(default=0.0, alias="X_GAIN_ERR", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_calib: float = Field(default=0.0, alias="X_OFFSET_CALIB", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_dispersion_calib: float = Field(default=0.0, alias="Y_DISPERSION_CALIB", frozen=True)
    y_dispersion_err: float = Field(default=0.0, alias="Y_DISPERSION_ERR", frozen=True)
    y_gain_calib: float = Field(default=0.0, alias="Y_GAIN_CALIB", frozen=True)
    y_gain_err: float = Field(default=0.0, alias="Y_GAIN_ERR", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_calib: float = Field(default=0.0, alias="Y_OFFSET_CALIB", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class KickerAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 18`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    h_displace : float
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    v_displace : float
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Kicker"]  # = "Kicker"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    h_displace: float = Field(default=0.0, alias="H_DISPLACE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    v_displace: float = Field(default=0.0, alias="V_DISPLACE", frozen=True)
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class LcavityAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 53`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    autoscale_amplitude : bool
    autoscale_phase : bool
    bl_hkick : float
    bl_vkick : float
    bs_field : float
    cavity_type : str
    coupler_angle : float
    coupler_at : str
    coupler_phase : float
    coupler_strength : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_loss : float
    e_tot : float
    e_tot_start : float
    field_autoscale : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    gradient : float
    gradient_err : float
    gradient_tot : float
    hkick : float
    integrator_order : int
    ks : float
    L : float
    l_active : float
    longitudinal_mode : int
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    n_cell : int
    n_rf_steps : int
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    p0c_start : float
    phi0 : float
    phi0_autoscale : float
    phi0_err : float
    phi0_multipass : float
    ref_time_start : float
    rf_frequency : float
    rf_wavelength : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    voltage : float
    voltage_err : float
    voltage_tot : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Lcavity"]  # = "Lcavity"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    autoscale_amplitude: bool = Field(default=False, alias="AUTOSCALE_AMPLITUDE", frozen=True)
    autoscale_phase: bool = Field(default=False, alias="AUTOSCALE_PHASE", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    bs_field: float = Field(default=0.0, alias="BS_FIELD", frozen=True)
    cavity_type: str = Field(default="", alias="CAVITY_TYPE", frozen=True)
    coupler_angle: float = Field(default=0.0, alias="COUPLER_ANGLE", frozen=True)
    coupler_at: str = Field(default="", alias="COUPLER_AT", frozen=True)
    coupler_phase: float = Field(default=0.0, alias="COUPLER_PHASE", frozen=True)
    coupler_strength: float = Field(default=0.0, alias="COUPLER_STRENGTH", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_loss: float = Field(default=0.0, alias="E_LOSS", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    e_tot_start: float = Field(default=0.0, alias="E_TOT_START", frozen=True)
    field_autoscale: float = Field(default=0.0, alias="FIELD_AUTOSCALE", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    gradient: float = Field(default=0.0, alias="GRADIENT", frozen=True)
    gradient_err: float = Field(default=0.0, alias="GRADIENT_ERR", frozen=True)
    gradient_tot: float = Field(default=0.0, alias="GRADIENT_TOT", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    ks: float = Field(default=0.0, alias="KS", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    l_active: float = Field(default=0.0, alias="L_ACTIVE", frozen=True)
    longitudinal_mode: int = Field(default=0, alias="LONGITUDINAL_MODE", frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_cell: int = Field(default=0, alias="N_CELL", frozen=True)
    n_rf_steps: int = Field(default=0, alias="N_RF_STEPS", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    p0c_start: float = Field(default=0.0, alias="P0C_START", frozen=True)
    phi0: float = Field(default=0.0, alias="PHI0", frozen=True)
    phi0_autoscale: float = Field(default=0.0, alias="PHI0_AUTOSCALE", frozen=True)
    phi0_err: float = Field(default=0.0, alias="PHI0_ERR", frozen=True)
    phi0_multipass: float = Field(default=0.0, alias="PHI0_MULTIPASS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    rf_frequency: float = Field(default=0.0, alias="RF_FREQUENCY", frozen=True)
    rf_wavelength: float = Field(default=0.0, alias="RF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    voltage: float = Field(default=0.0, alias="VOLTAGE", frozen=True)
    voltage_err: float = Field(default=0.0, alias="VOLTAGE_ERR", frozen=True)
    voltage_tot: float = Field(default=0.0, alias="VOLTAGE_TOT", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class MarkerAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 59`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    crunch : float
    crunch_calib : float
    de_eta_meas : float
    delta_ref_time : float
    e_tot : float
    L : float
    lord_status : str
    n_sample : float
    noise : float
    offset_moves_aperture : bool
    osc_amplitude : float
    p0c : float
    ref_time_start : float
    slave_status : str
    tilt : float
    tilt_calib : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_dispersion_calib : float
    x_dispersion_err : float
    x_gain_calib : float
    x_gain_err : float
    x_offset : float
    x_offset_calib : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_dispersion_calib : float
    y_dispersion_err : float
    y_gain_calib : float
    y_gain_err : float
    y_offset : float
    y_offset_calib : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Marker"]  # = "Marker"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    crunch: float = Field(default=0.0, alias="CRUNCH", frozen=True)
    crunch_calib: float = Field(default=0.0, alias="CRUNCH_CALIB", frozen=True)
    de_eta_meas: float = Field(default=0.0, alias="DE_ETA_MEAS", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_sample: float = Field(default=0.0, alias="N_SAMPLE", frozen=True)
    noise: float = Field(default=0.0, alias="NOISE", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    osc_amplitude: float = Field(default=0.0, alias="OSC_AMPLITUDE", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_calib: float = Field(default=0.0, alias="TILT_CALIB", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_dispersion_calib: float = Field(default=0.0, alias="X_DISPERSION_CALIB", frozen=True)
    x_dispersion_err: float = Field(default=0.0, alias="X_DISPERSION_ERR", frozen=True)
    x_gain_calib: float = Field(default=0.0, alias="X_GAIN_CALIB", frozen=True)
    x_gain_err: float = Field(default=0.0, alias="X_GAIN_ERR", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_calib: float = Field(default=0.0, alias="X_OFFSET_CALIB", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_dispersion_calib: float = Field(default=0.0, alias="Y_DISPERSION_CALIB", frozen=True)
    y_dispersion_err: float = Field(default=0.0, alias="Y_DISPERSION_ERR", frozen=True)
    y_gain_calib: float = Field(default=0.0, alias="Y_GAIN_CALIB", frozen=True)
    y_gain_err: float = Field(default=0.0, alias="Y_GAIN_ERR", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_calib: float = Field(default=0.0, alias="Y_OFFSET_CALIB", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class MaskAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 1`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    e_tot : float
    field_scale_factor : float
    lord_status : str
    mode : str
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    ref_wavelength : float
    slave_status : str
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Mask"]  # = "Mask"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_scale_factor: float = Field(default=0.0, alias="FIELD_SCALE_FACTOR", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    mode: str = Field(default="", alias="MODE", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    ref_wavelength: float = Field(default=0.0, alias="REF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class MatchAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 19`, for example.

    Attributes
    ----------
    alpha_a0 : float
    alpha_a1 : float
    alpha_b0 : float
    alpha_b1 : float
    aperture_at : str
    aperture_type : str
    beta_a0 : float
    beta_a1 : float
    beta_b0 : float
    beta_b1 : float
    c11_mat0 : float
    c11_mat1 : float
    c12_mat0 : float
    c12_mat1 : float
    c21_mat0 : float
    c21_mat1 : float
    c22_mat0 : float
    c22_mat1 : float
    delta_ref_time : float
    delta_time : float
    dphi_a : float
    dphi_b : float
    e_tot : float
    eta_x0 : float
    eta_x1 : float
    eta_y0 : float
    eta_y1 : float
    etap_x0 : float
    etap_x1 : float
    etap_y0 : float
    etap_y1 : float
    kick0 : str
    L : float
    lord_status : str
    matrix : str
    mode_flip0 : bool
    mode_flip1 : bool
    offset_moves_aperture : bool
    p0c : float
    px0 : float
    px1 : float
    py0 : float
    py1 : float
    pz0 : float
    pz1 : float
    recalc : bool
    ref_time_start : float
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    x0 : float
    x1 : float
    x1_limit : float
    x2_limit : float
    y0 : float
    y1 : float
    y1_limit : float
    y2_limit : float
    z0 : float
    z1 : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Match"]  # = "Match"

    alpha_a0: float = Field(default=0.0, alias="ALPHA_A0", frozen=True)
    alpha_a1: float = Field(default=0.0, alias="ALPHA_A1", frozen=True)
    alpha_b0: float = Field(default=0.0, alias="ALPHA_B0", frozen=True)
    alpha_b1: float = Field(default=0.0, alias="ALPHA_B1", frozen=True)
    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    beta_a0: float = Field(default=0.0, alias="BETA_A0", frozen=True)
    beta_a1: float = Field(default=0.0, alias="BETA_A1", frozen=True)
    beta_b0: float = Field(default=0.0, alias="BETA_B0", frozen=True)
    beta_b1: float = Field(default=0.0, alias="BETA_B1", frozen=True)
    c11_mat0: float = Field(default=0.0, alias="C11_MAT0", frozen=True)
    c11_mat1: float = Field(default=0.0, alias="C11_MAT1", frozen=True)
    c12_mat0: float = Field(default=0.0, alias="C12_MAT0", frozen=True)
    c12_mat1: float = Field(default=0.0, alias="C12_MAT1", frozen=True)
    c21_mat0: float = Field(default=0.0, alias="C21_MAT0", frozen=True)
    c21_mat1: float = Field(default=0.0, alias="C21_MAT1", frozen=True)
    c22_mat0: float = Field(default=0.0, alias="C22_MAT0", frozen=True)
    c22_mat1: float = Field(default=0.0, alias="C22_MAT1", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    delta_time: float = Field(default=0.0, alias="DELTA_TIME", frozen=True)
    dphi_a: float = Field(default=0.0, alias="DPHI_A", frozen=True)
    dphi_b: float = Field(default=0.0, alias="DPHI_B", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    eta_x0: float = Field(default=0.0, alias="ETA_X0", frozen=True)
    eta_x1: float = Field(default=0.0, alias="ETA_X1", frozen=True)
    eta_y0: float = Field(default=0.0, alias="ETA_Y0", frozen=True)
    eta_y1: float = Field(default=0.0, alias="ETA_Y1", frozen=True)
    etap_x0: float = Field(default=0.0, alias="ETAP_X0", frozen=True)
    etap_x1: float = Field(default=0.0, alias="ETAP_X1", frozen=True)
    etap_y0: float = Field(default=0.0, alias="ETAP_Y0", frozen=True)
    etap_y1: float = Field(default=0.0, alias="ETAP_Y1", frozen=True)
    kick0: str = Field(default="", alias="KICK0", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    matrix: str = Field(default="", alias="MATRIX", frozen=True)
    mode_flip0: bool = Field(default=False, alias="MODE_FLIP0", frozen=True)
    mode_flip1: bool = Field(default=False, alias="MODE_FLIP1", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    px0: float = Field(default=0.0, alias="PX0", frozen=True)
    px1: float = Field(default=0.0, alias="PX1", frozen=True)
    py0: float = Field(default=0.0, alias="PY0", frozen=True)
    py1: float = Field(default=0.0, alias="PY1", frozen=True)
    pz0: float = Field(default=0.0, alias="PZ0", frozen=True)
    pz1: float = Field(default=0.0, alias="PZ1", frozen=True)
    recalc: bool = Field(default=False, alias="RECALC", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x0: float = Field(default=0.0, alias="X0", frozen=True)
    x1: float = Field(default=0.0, alias="X1", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    y0: float = Field(default=0.0, alias="Y0", frozen=True)
    y1: float = Field(default=0.0, alias="Y1", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    z0: float = Field(default=0.0, alias="Z0", frozen=True)
    z1: float = Field(default=0.0, alias="Z1", frozen=True)


class MonitorAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 20`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    crunch : float
    crunch_calib : float
    csr_ds_step : float
    de_eta_meas : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    n_sample : float
    noise : float
    num_steps : int
    offset_moves_aperture : bool
    osc_amplitude : float
    p0c : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_calib : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_dispersion_calib : float
    x_dispersion_err : float
    x_gain_calib : float
    x_gain_err : float
    x_offset : float
    x_offset_calib : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_dispersion_calib : float
    y_dispersion_err : float
    y_gain_calib : float
    y_gain_err : float
    y_offset : float
    y_offset_calib : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Monitor"]  # = "Monitor"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    crunch: float = Field(default=0.0, alias="CRUNCH", frozen=True)
    crunch_calib: float = Field(default=0.0, alias="CRUNCH_CALIB", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    de_eta_meas: float = Field(default=0.0, alias="DE_ETA_MEAS", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_sample: float = Field(default=0.0, alias="N_SAMPLE", frozen=True)
    noise: float = Field(default=0.0, alias="NOISE", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    osc_amplitude: float = Field(default=0.0, alias="OSC_AMPLITUDE", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_calib: float = Field(default=0.0, alias="TILT_CALIB", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_dispersion_calib: float = Field(default=0.0, alias="X_DISPERSION_CALIB", frozen=True)
    x_dispersion_err: float = Field(default=0.0, alias="X_DISPERSION_ERR", frozen=True)
    x_gain_calib: float = Field(default=0.0, alias="X_GAIN_CALIB", frozen=True)
    x_gain_err: float = Field(default=0.0, alias="X_GAIN_ERR", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_calib: float = Field(default=0.0, alias="X_OFFSET_CALIB", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_dispersion_calib: float = Field(default=0.0, alias="Y_DISPERSION_CALIB", frozen=True)
    y_dispersion_err: float = Field(default=0.0, alias="Y_DISPERSION_ERR", frozen=True)
    y_gain_calib: float = Field(default=0.0, alias="Y_GAIN_CALIB", frozen=True)
    y_gain_err: float = Field(default=0.0, alias="Y_GAIN_ERR", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_calib: float = Field(default=0.0, alias="Y_OFFSET_CALIB", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class Multilayer_MirrorAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 2`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    d1_thickness : float
    d2_thickness : float
    delta_ref_time : float
    e_tot : float
    graze_angle : float
    L : float
    lord_status : str
    n_cell : int
    offset_moves_aperture : bool
    p0c : float
    ref_tilt : float
    ref_tilt_tot : float
    ref_time_start : float
    ref_wavelength : float
    slave_status : str
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    v1_unitcell : float
    v2_unitcell : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Multilayer_Mirror"]  # = "Multilayer_Mirror"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    d1_thickness: float = Field(default=0.0, alias="D1_THICKNESS", frozen=True)
    d2_thickness: float = Field(default=0.0, alias="D2_THICKNESS", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    graze_angle: float = Field(default=0.0, alias="GRAZE_ANGLE", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_cell: int = Field(default=0, alias="N_CELL", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_tilt: float = Field(default=0.0, alias="REF_TILT", frozen=True)
    ref_tilt_tot: float = Field(default=0.0, alias="REF_TILT_TOT", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    ref_wavelength: float = Field(default=0.0, alias="REF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    v1_unitcell: float = Field(default=0.0, alias="V1_UNITCELL", frozen=True)
    v2_unitcell: float = Field(default=0.0, alias="V2_UNITCELL", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class MultipoleAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 21`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    e_tot : float
    field_master : bool
    L : float
    lord_status : str
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    slave_status : str
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Multipole"]  # = "Multipole"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class OctupoleAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 22`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    b3_gradient : float
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    k3 : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Octupole"]  # = "Octupole"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    b3_gradient: float = Field(default=0.0, alias="B3_GRADIENT", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    k3: float = Field(default=0.0, alias="K3", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class OverlayAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 14`, for example.

    Attributes
    ----------
    gang : bool
    interpolation : str
    lord_status : str
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Overlay"]  # = "Overlay"

    gang: bool = Field(default=False, alias="GANG", frozen=True)
    interpolation: str = Field(default="", alias="INTERPOLATION", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )


class PatchAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 23`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    csr_ds_step : float
    delta_ref_time : float
    downstream_ele_dir : int
    e_tot : float
    e_tot_offset : float
    e_tot_set : float
    e_tot_start : float
    flexible : bool
    L : float
    lord_status : str
    offset_moves_aperture : bool
    p0c : float
    p0c_set : float
    p0c_start : float
    ref_coords : str
    ref_time_start : float
    slave_status : str
    t_offset : float
    tilt : float
    units : dict[str, str]
        Per-attribute unit information.
    upstream_ele_dir : int
    user_sets_length : bool
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_pitch : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_pitch : float
    z_offset : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Patch"]  # = "Patch"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    downstream_ele_dir: int = Field(default=0, alias="DOWNSTREAM_ELE_DIR", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    e_tot_offset: float = Field(default=0.0, alias="E_TOT_OFFSET", frozen=True)
    e_tot_set: float = Field(default=0.0, alias="E_TOT_SET", frozen=True)
    e_tot_start: float = Field(default=0.0, alias="E_TOT_START", frozen=True)
    flexible: bool = Field(default=False, alias="FLEXIBLE", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    p0c_set: float = Field(default=0.0, alias="P0C_SET", frozen=True)
    p0c_start: float = Field(default=0.0, alias="P0C_START", frozen=True)
    ref_coords: str = Field(default="", alias="REF_COORDS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    t_offset: float = Field(default=0.0, alias="T_OFFSET", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    upstream_ele_dir: int = Field(default=0, alias="UPSTREAM_ELE_DIR", frozen=True)
    user_sets_length: bool = Field(default=False, alias="USER_SETS_LENGTH", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)


class Photon_ForkAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 2`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    direction : int
    e_tot : float
    ix_to_branch : int
    ix_to_element : int
    L : float
    lord_status : str
    new_branch : bool
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    y1_limit : float
    y2_limit : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Photon_Fork"]  # = "Photon_Fork"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    direction: int = Field(default=0, alias="DIRECTION", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    ix_to_branch: int = Field(default=0, alias="IX_TO_BRANCH", frozen=True)
    ix_to_element: int = Field(default=0, alias="IX_TO_ELEMENT", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    new_branch: bool = Field(default=False, alias="NEW_BRANCH", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)


class Photon_InitAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 1`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_ref_time : float
    ds_slice : float
    e2_center : float
    e2_probability : float
    e_center : float
    e_center_relative_to_ref : bool
    e_field_x : float
    e_field_y : float
    e_tot : float
    energy_distribution : str
    L : float
    lord_status : str
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    ref_wavelength : float
    scale_field_to_one : bool
    sig_e : float
    sig_e2 : float
    sig_vx : float
    sig_vy : float
    sig_x : float
    sig_y : float
    sig_z : float
    slave_status : str
    spatial_distribution : str
    tilt : float
    tilt_tot : float
    transverse_sigma_cut : float
    units : dict[str, str]
        Per-attribute unit information.
    velocity_distribution : str
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Photon_Init"]  # = "Photon_Init"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_slice: float = Field(default=0.0, alias="DS_SLICE", frozen=True)
    e2_center: float = Field(default=0.0, alias="E2_CENTER", frozen=True)
    e2_probability: float = Field(default=0.0, alias="E2_PROBABILITY", frozen=True)
    e_center: float = Field(default=0.0, alias="E_CENTER", frozen=True)
    e_center_relative_to_ref: bool = Field(
        default=False, alias="E_CENTER_RELATIVE_TO_REF", frozen=True
    )
    e_field_x: float = Field(default=0.0, alias="E_FIELD_X", frozen=True)
    e_field_y: float = Field(default=0.0, alias="E_FIELD_Y", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    energy_distribution: str = Field(default="", alias="ENERGY_DISTRIBUTION", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_status: str = Field(default="", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    ref_wavelength: float = Field(default=0.0, alias="REF_WAVELENGTH", frozen=True)
    scale_field_to_one: bool = Field(default=False, alias="SCALE_FIELD_TO_ONE", frozen=True)
    sig_e: float = Field(default=0.0, alias="SIG_E", frozen=True)
    sig_e2: float = Field(default=0.0, alias="SIG_E2", frozen=True)
    sig_vx: float = Field(default=0.0, alias="SIG_VX", frozen=True)
    sig_vy: float = Field(default=0.0, alias="SIG_VY", frozen=True)
    sig_x: float = Field(default=0.0, alias="SIG_X", frozen=True)
    sig_y: float = Field(default=0.0, alias="SIG_Y", frozen=True)
    sig_z: float = Field(default=0.0, alias="SIG_Z", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spatial_distribution: str = Field(default="", alias="SPATIAL_DISTRIBUTION", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    transverse_sigma_cut: float = Field(default=0.0, alias="TRANSVERSE_SIGMA_CUT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    velocity_distribution: str = Field(default="", alias="VELOCITY_DISTRIBUTION", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class PipeAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 2`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    crunch : float
    crunch_calib : float
    csr_ds_step : float
    de_eta_meas : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    n_sample : float
    noise : float
    num_steps : int
    offset_moves_aperture : bool
    osc_amplitude : float
    p0c : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_calib : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_dispersion_calib : float
    x_dispersion_err : float
    x_gain_calib : float
    x_gain_err : float
    x_offset : float
    x_offset_calib : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_dispersion_calib : float
    y_dispersion_err : float
    y_gain_calib : float
    y_gain_err : float
    y_offset : float
    y_offset_calib : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Pipe"]  # = "Pipe"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    crunch: float = Field(default=0.0, alias="CRUNCH", frozen=True)
    crunch_calib: float = Field(default=0.0, alias="CRUNCH_CALIB", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    de_eta_meas: float = Field(default=0.0, alias="DE_ETA_MEAS", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_sample: float = Field(default=0.0, alias="N_SAMPLE", frozen=True)
    noise: float = Field(default=0.0, alias="NOISE", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    osc_amplitude: float = Field(default=0.0, alias="OSC_AMPLITUDE", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_calib: float = Field(default=0.0, alias="TILT_CALIB", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_dispersion_calib: float = Field(default=0.0, alias="X_DISPERSION_CALIB", frozen=True)
    x_dispersion_err: float = Field(default=0.0, alias="X_DISPERSION_ERR", frozen=True)
    x_gain_calib: float = Field(default=0.0, alias="X_GAIN_CALIB", frozen=True)
    x_gain_err: float = Field(default=0.0, alias="X_GAIN_ERR", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_calib: float = Field(default=0.0, alias="X_OFFSET_CALIB", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_dispersion_calib: float = Field(default=0.0, alias="Y_DISPERSION_CALIB", frozen=True)
    y_dispersion_err: float = Field(default=0.0, alias="Y_DISPERSION_ERR", frozen=True)
    y_gain_calib: float = Field(default=0.0, alias="Y_GAIN_CALIB", frozen=True)
    y_gain_err: float = Field(default=0.0, alias="Y_GAIN_ERR", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_calib: float = Field(default=0.0, alias="Y_OFFSET_CALIB", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class QuadrupoleAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 24`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    b1_gradient : float
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fq1 : float
    fq2 : float
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    k1 : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Quadrupole"]  # = "Quadrupole"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    b1_gradient: float = Field(default=0.0, alias="B1_GRADIENT", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fq1: float = Field(default=0.0, alias="FQ1", frozen=True)
    fq2: float = Field(default=0.0, alias="FQ2", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    k1: float = Field(default=0.0, alias="K1", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class RamperAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 26`, for example.

    Attributes
    ----------
    interpolation : str
    lord_status : str
    slave_status : str
    units : dict[str, str]
        Per-attribute unit information.
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Ramper"]  # = "Ramper"

    interpolation: str = Field(default="", alias="INTERPOLATION", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )


class RCollimatorAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 29`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    px_aperture_center : float
    px_aperture_width2 : float
    py_aperture_center : float
    py_aperture_width2 : float
    pz_aperture_center : float
    pz_aperture_width2 : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_aperture_center : float
    z_aperture_width2 : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["RCollimator"]  # = "RCollimator"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    px_aperture_center: float = Field(default=0.0, alias="PX_APERTURE_CENTER", frozen=True)
    px_aperture_width2: float = Field(default=0.0, alias="PX_APERTURE_WIDTH2", frozen=True)
    py_aperture_center: float = Field(default=0.0, alias="PY_APERTURE_CENTER", frozen=True)
    py_aperture_width2: float = Field(default=0.0, alias="PY_APERTURE_WIDTH2", frozen=True)
    pz_aperture_center: float = Field(default=0.0, alias="PZ_APERTURE_CENTER", frozen=True)
    pz_aperture_width2: float = Field(default=0.0, alias="PZ_APERTURE_WIDTH2", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_aperture_center: float = Field(default=0.0, alias="Z_APERTURE_CENTER", frozen=True)
    z_aperture_width2: float = Field(default=0.0, alias="Z_APERTURE_WIDTH2", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class RFCavityAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 30`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    autoscale_amplitude : bool
    autoscale_phase : bool
    bl_hkick : float
    bl_vkick : float
    cavity_type : str
    coupler_angle : float
    coupler_at : str
    coupler_phase : float
    coupler_strength : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_autoscale : float
    fringe_at : str
    fringe_type : str
    gradient : float
    harmon : float
    harmon_master : bool
    hkick : float
    integrator_order : int
    L : float
    l_active : float
    longitudinal_mode : int
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    n_cell : int
    n_rf_steps : int
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    phi0 : float
    phi0_autoscale : float
    phi0_multipass : float
    ref_time_start : float
    rf_frequency : float
    rf_wavelength : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    voltage : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["RFCavity"]  # = "RFCavity"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    autoscale_amplitude: bool = Field(default=False, alias="AUTOSCALE_AMPLITUDE", frozen=True)
    autoscale_phase: bool = Field(default=False, alias="AUTOSCALE_PHASE", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    cavity_type: str = Field(default="", alias="CAVITY_TYPE", frozen=True)
    coupler_angle: float = Field(default=0.0, alias="COUPLER_ANGLE", frozen=True)
    coupler_at: str = Field(default="", alias="COUPLER_AT", frozen=True)
    coupler_phase: float = Field(default=0.0, alias="COUPLER_PHASE", frozen=True)
    coupler_strength: float = Field(default=0.0, alias="COUPLER_STRENGTH", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_autoscale: float = Field(default=0.0, alias="FIELD_AUTOSCALE", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    gradient: float = Field(default=0.0, alias="GRADIENT", frozen=True)
    harmon: float = Field(default=0.0, alias="HARMON", frozen=True)
    harmon_master: bool = Field(default=False, alias="HARMON_MASTER", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    l_active: float = Field(default=0.0, alias="L_ACTIVE", frozen=True)
    longitudinal_mode: int = Field(default=0, alias="LONGITUDINAL_MODE", frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_cell: int = Field(default=0, alias="N_CELL", frozen=True)
    n_rf_steps: int = Field(default=0, alias="N_RF_STEPS", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    phi0: float = Field(default=0.0, alias="PHI0", frozen=True)
    phi0_autoscale: float = Field(default=0.0, alias="PHI0_AUTOSCALE", frozen=True)
    phi0_multipass: float = Field(default=0.0, alias="PHI0_MULTIPASS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    rf_frequency: float = Field(default=0.0, alias="RF_FREQUENCY", frozen=True)
    rf_wavelength: float = Field(default=0.0, alias="RF_WAVELENGTH", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    voltage: float = Field(default=0.0, alias="VOLTAGE", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class Sad_MultAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 33`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bs_field : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e1 : float
    e2 : float
    e_tot : float
    eps_step_scale : float
    fb1 : float
    fb2 : float
    fq1 : float
    fq2 : float
    fringe_at : str
    fringe_type : str
    integrator_order : int
    ks : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    rho : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_mult : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_mult : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Sad_Mult"]  # = "Sad_Mult"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bs_field: float = Field(default=0.0, alias="BS_FIELD", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e1: float = Field(default=0.0, alias="E1", frozen=True)
    e2: float = Field(default=0.0, alias="E2", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    eps_step_scale: float = Field(default=0.0, alias="EPS_STEP_SCALE", frozen=True)
    fb1: float = Field(default=0.0, alias="FB1", frozen=True)
    fb2: float = Field(default=0.0, alias="FB2", frozen=True)
    fq1: float = Field(default=0.0, alias="FQ1", frozen=True)
    fq2: float = Field(default=0.0, alias="FQ2", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    ks: float = Field(default=0.0, alias="KS", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    rho: float = Field(default=0.0, alias="RHO", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_mult: float = Field(default=0.0, alias="X_OFFSET_MULT", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_mult: float = Field(default=0.0, alias="Y_OFFSET_MULT", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class SBendAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 35`, for example.

    Attributes
    ----------
    angle : float
    aperture_at : str
    aperture_type : str
    b1_gradient : float
    b2_gradient : float
    b_field : float
    b_field_tot : float
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    db_field : float
    delta_ref_time : float
    dg : float
    ds_step : float
    e1 : float
    e2 : float
    e_tot : float
    exact_multipoles : str
    fiducial_pt : str
    field_master : bool
    fint : float
    fintx : float
    fringe_at : str
    fringe_type : str
    g : float
    g_tot : float
    h1 : float
    h2 : float
    hgap : float
    hgapx : float
    hkick : float
    integrator_order : int
    k1 : float
    k2 : float
    L : float
    l_chord : float
    l_rectangle : float
    l_sagitta : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    ptc_field_geometry : str
    ptc_fringe_geometry : str
    r0_elec : float
    r0_mag : float
    ref_tilt : float
    ref_tilt_tot : float
    ref_time_start : float
    rho : float
    roll : float
    roll_tot : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["SBend"]  # = "SBend"

    angle: float = Field(default=0.0, alias="ANGLE", frozen=True)
    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    b1_gradient: float = Field(default=0.0, alias="B1_GRADIENT", frozen=True)
    b2_gradient: float = Field(default=0.0, alias="B2_GRADIENT", frozen=True)
    b_field: float = Field(default=0.0, alias="B_FIELD", frozen=True)
    b_field_tot: float = Field(default=0.0, alias="B_FIELD_TOT", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    db_field: float = Field(default=0.0, alias="DB_FIELD", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    dg: float = Field(default=0.0, alias="DG", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e1: float = Field(default=0.0, alias="E1", frozen=True)
    e2: float = Field(default=0.0, alias="E2", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    exact_multipoles: str = Field(default="", alias="EXACT_MULTIPOLES", frozen=True)
    fiducial_pt: str = Field(default="", alias="FIDUCIAL_PT", frozen=True)
    field_master: bool = Field(default=False)
    fint: float = Field(default=0.0, alias="FINT", frozen=True)
    fintx: float = Field(default=0.0, alias="FINTX", frozen=True)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    g: float = Field(default=0.0, alias="G", frozen=True)
    g_tot: float = Field(default=0.0, alias="G_TOT", frozen=True)
    h1: float = Field(default=0.0, alias="H1", frozen=True)
    h2: float = Field(default=0.0, alias="H2", frozen=True)
    hgap: float = Field(default=0.0, alias="HGAP", frozen=True)
    hgapx: float = Field(default=0.0, alias="HGAPX", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    k1: float = Field(default=0.0, alias="K1", frozen=True)
    k2: float = Field(default=0.0, alias="K2", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    l_chord: float = Field(default=0.0, alias="L_CHORD", frozen=True)
    l_rectangle: float = Field(default=0.0, alias="L_RECTANGLE", frozen=True)
    l_sagitta: float = Field(default=0.0, alias="L_SAGITTA", frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    ptc_field_geometry: str = Field(default="", alias="PTC_FIELD_GEOMETRY", frozen=True)
    ptc_fringe_geometry: str = Field(default="", alias="PTC_FRINGE_GEOMETRY", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_tilt: float = Field(default=0.0, alias="REF_TILT", frozen=True)
    ref_tilt_tot: float = Field(default=0.0, alias="REF_TILT_TOT", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    rho: float = Field(default=0.0, alias="RHO", frozen=True)
    roll: float = Field(default=0.0, alias="ROLL", frozen=True)
    roll_tot: float = Field(default=0.0, alias="ROLL_TOT", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class SextupoleAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 42`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    b2_gradient : float
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    k2 : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Sextupole"]  # = "Sextupole"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    b2_gradient: float = Field(default=0.0, alias="B2_GRADIENT", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    k2: float = Field(default=0.0, alias="K2", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class Sol_QuadAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 45`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    b1_gradient : float
    bl_hkick : float
    bl_vkick : float
    bs_field : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    k1 : float
    ks : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Sol_Quad"]  # = "Sol_Quad"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    b1_gradient: float = Field(default=0.0, alias="B1_GRADIENT", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    bs_field: float = Field(default=0.0, alias="BS_FIELD", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    k1: float = Field(default=0.0, alias="K1", frozen=True)
    ks: float = Field(default=0.0, alias="KS", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class SolenoidAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 43`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    bs_field : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    ks : float
    L : float
    l_soft_edge : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    r_solenoid : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Solenoid"]  # = "Solenoid"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    bs_field: float = Field(default=0.0, alias="BS_FIELD", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    ks: float = Field(default=0.0, alias="KS", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    l_soft_edge: float = Field(default=0.0, alias="L_SOFT_EDGE", frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    r_solenoid: float = Field(default=0.0, alias="R_SOLENOID", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class TaylorAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 48`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    delta_e_ref : float
    delta_ref_time : float
    e_tot : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    offset_moves_aperture : bool
    p0c : float
    ref_time_start : float
    slave_status : str
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Taylor"]  # = "Taylor"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    delta_e_ref: float = Field(default=0.0, alias="DELTA_E_REF", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class Thick_MultipoleAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 47`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    hkick : float
    integrator_order : int
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Thick_Multipole"]  # = "Thick_Multipole"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class VKickerAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 49`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    bl_kick : float
    csr_ds_step : float
    delta_ref_time : float
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    integrator_order : int
    kick : float
    L : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    num_steps : int
    offset_moves_aperture : bool
    p0c : float
    ptc_canonical_coords : bool
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["VKicker"]  # = "VKicker"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    bl_kick: float = Field(default=0.0, alias="BL_KICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    kick: float = Field(default=0.0, alias="KICK", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


class WigglerAttributes(TaoAttributesModel):
    """
    Structure which corresponds to Tao `pipe ele:gen_attribs 50`, for example.

    Attributes
    ----------
    aperture_at : str
    aperture_type : str
    b_max : float
    bl_hkick : float
    bl_vkick : float
    csr_ds_step : float
    delta_ref_time : float
    delta_ref_time_user_set : bool
    ds_step : float
    e_tot : float
    field_master : bool
    fringe_at : str
    fringe_type : str
    g_max : float
    hkick : float
    integrator_order : int
    k1x : float
    k1y : float
    kx : float
    L : float
    l_period : float
    lord_pad1 : float
    lord_pad2 : float
    lord_status : str
    n_period : float
    num_steps : int
    offset_moves_aperture : bool
    osc_amplitude : float
    p0c : float
    polarity : float
    ptc_canonical_coords : bool
    r0_elec : float
    r0_mag : float
    ref_time_start : float
    slave_status : str
    spin_fringe_on : bool
    static_linear_map : bool
    tilt : float
    tilt_tot : float
    units : dict[str, str]
        Per-attribute unit information.
    vkick : float
    x1_limit : float
    x2_limit : float
    x_offset : float
    x_offset_tot : float
    x_pitch : float
    x_pitch_tot : float
    y1_limit : float
    y2_limit : float
    y_offset : float
    y_offset_tot : float
    y_pitch : float
    y_pitch_tot : float
    z_offset : float
    z_offset_tot : float
    """

    _tao_skip_if_0_: ClassVar[tuple[str, ...]] = ()
    key: Literal["Wiggler"]  # = "Wiggler"

    aperture_at: str = Field(default="")
    aperture_type: str = Field(default="")
    b_max: float = Field(default=0.0, alias="B_MAX", frozen=True)
    bl_hkick: float = Field(default=0.0, alias="BL_HKICK", frozen=True)
    bl_vkick: float = Field(default=0.0, alias="BL_VKICK", frozen=True)
    csr_ds_step: float = Field(default=0.0, alias="CSR_DS_STEP", frozen=True)
    delta_ref_time: float = Field(default=0.0, alias="DELTA_REF_TIME", frozen=True)
    delta_ref_time_user_set: bool = Field(
        default=False, alias="DELTA_REF_TIME_USER_SET", frozen=True
    )
    ds_step: float = Field(default=0.0, alias="DS_STEP", frozen=True)
    e_tot: float = Field(default=0.0, alias="E_TOT", frozen=True)
    field_master: bool = Field(default=False)
    fringe_at: str = Field(default="", alias="FRINGE_AT", frozen=True)
    fringe_type: str = Field(default="", alias="FRINGE_TYPE", frozen=True)
    g_max: float = Field(default=0.0, alias="G_MAX", frozen=True)
    hkick: float = Field(default=0.0, alias="HKICK", frozen=True)
    integrator_order: int = Field(default=0, alias="INTEGRATOR_ORDER", frozen=True)
    k1x: float = Field(default=0.0, alias="K1X", frozen=True)
    k1y: float = Field(default=0.0, alias="K1Y", frozen=True)
    kx: float = Field(default=0.0, alias="KX", frozen=True)
    L: float = Field(default=0.0, frozen=True)
    l_period: float = Field(default=0.0, alias="L_PERIOD", frozen=True)
    lord_pad1: float = Field(default=0.0, alias="LORD_PAD1", frozen=True)
    lord_pad2: float = Field(default=0.0, alias="LORD_PAD2", frozen=True)
    lord_status: str = Field(default="", frozen=True)
    n_period: float = Field(default=0.0, alias="N_PERIOD", frozen=True)
    num_steps: int = Field(default=0, alias="NUM_STEPS", frozen=True)
    offset_moves_aperture: bool = Field(default=False)
    osc_amplitude: float = Field(default=0.0, alias="OSC_AMPLITUDE", frozen=True)
    p0c: float = Field(default=0.0, alias="P0C", frozen=True)
    polarity: float = Field(default=0.0, alias="POLARITY", frozen=True)
    ptc_canonical_coords: bool = Field(default=False, alias="PTC_CANONICAL_COORDS", frozen=True)
    r0_elec: float = Field(default=0.0, alias="R0_ELEC", frozen=True)
    r0_mag: float = Field(default=0.0, alias="R0_MAG", frozen=True)
    ref_time_start: float = Field(default=0.0, alias="REF_TIME_START", frozen=True)
    slave_status: str = Field(default="", frozen=True)
    spin_fringe_on: bool = Field(default=False, alias="SPIN_FRINGE_ON", frozen=True)
    static_linear_map: bool = Field(default=False, alias="STATIC_LINEAR_MAP", frozen=True)
    tilt: float = Field(default=0.0, alias="TILT", frozen=True)
    tilt_tot: float = Field(default=0.0, alias="TILT_TOT", frozen=True)
    units: dict[str, str] = Field(
        default=None, description="Per-attribute unit information.", alias="units", frozen=True
    )
    vkick: float = Field(default=0.0, alias="VKICK", frozen=True)
    x1_limit: float = Field(default=0.0, alias="X1_LIMIT", frozen=True)
    x2_limit: float = Field(default=0.0, alias="X2_LIMIT", frozen=True)
    x_offset: float = Field(default=0.0, alias="X_OFFSET", frozen=True)
    x_offset_tot: float = Field(default=0.0, alias="X_OFFSET_TOT", frozen=True)
    x_pitch: float = Field(default=0.0, alias="X_PITCH", frozen=True)
    x_pitch_tot: float = Field(default=0.0, alias="X_PITCH_TOT", frozen=True)
    y1_limit: float = Field(default=0.0, alias="Y1_LIMIT", frozen=True)
    y2_limit: float = Field(default=0.0, alias="Y2_LIMIT", frozen=True)
    y_offset: float = Field(default=0.0, alias="Y_OFFSET", frozen=True)
    y_offset_tot: float = Field(default=0.0, alias="Y_OFFSET_TOT", frozen=True)
    y_pitch: float = Field(default=0.0, alias="Y_PITCH", frozen=True)
    y_pitch_tot: float = Field(default=0.0, alias="Y_PITCH_TOT", frozen=True)
    z_offset: float = Field(default=0.0, alias="Z_OFFSET", frozen=True)
    z_offset_tot: float = Field(default=0.0, alias="Z_OFFSET_TOT", frozen=True)


GeneralAttributes = (
    Beginning_EleAttributes
    | DriftAttributes
    | LcavityAttributes
    | MarkerAttributes
    | ECollimatorAttributes
    | RCollimatorAttributes
    | Crab_CavityAttributes
    | PatchAttributes
    | QuadrupoleAttributes
    | RFCavityAttributes
    | TaylorAttributes
    | SBendAttributes
    | EM_FieldAttributes
    | SolenoidAttributes
    | OctupoleAttributes
    | MatchAttributes
    | SextupoleAttributes
    | MultipoleAttributes
    | ELSeparatorAttributes
    | AB_multipoleAttributes
    | HKickerAttributes
    | InstrumentAttributes
    | KickerAttributes
    | MonitorAttributes
    | Sad_MultAttributes
    | Sol_QuadAttributes
    | VKickerAttributes
    | WigglerAttributes
    | AC_KickerAttributes
    | BeamBeamAttributes
    | FiducialAttributes
    | Floor_ShiftAttributes
    | GKickerAttributes
    | Thick_MultipoleAttributes
    | E_GunAttributes
    | OverlayAttributes
    | GroupAttributes
    | RamperAttributes
    | PipeAttributes
    | GirderAttributes
    | Photon_ForkAttributes
    | CrystalAttributes
    | Photon_InitAttributes
    | ForkAttributes
    | Multilayer_MirrorAttributes
    | DetectorAttributes
    | MaskAttributes
)


key_to_generalattributes: dict[str, type[pydantic.BaseModel]] = {
    "Beginning_Ele": Beginning_EleAttributes,
    "Drift": DriftAttributes,
    "Lcavity": LcavityAttributes,
    "Marker": MarkerAttributes,
    "ECollimator": ECollimatorAttributes,
    "RCollimator": RCollimatorAttributes,
    "Crab_Cavity": Crab_CavityAttributes,
    "Patch": PatchAttributes,
    "Quadrupole": QuadrupoleAttributes,
    "RFCavity": RFCavityAttributes,
    "Taylor": TaylorAttributes,
    "SBend": SBendAttributes,
    "EM_Field": EM_FieldAttributes,
    "Solenoid": SolenoidAttributes,
    "Octupole": OctupoleAttributes,
    "Match": MatchAttributes,
    "Sextupole": SextupoleAttributes,
    "Multipole": MultipoleAttributes,
    "ELSeparator": ELSeparatorAttributes,
    "AB_multipole": AB_multipoleAttributes,
    "HKicker": HKickerAttributes,
    "Instrument": InstrumentAttributes,
    "Kicker": KickerAttributes,
    "Monitor": MonitorAttributes,
    "Sad_Mult": Sad_MultAttributes,
    "Sol_Quad": Sol_QuadAttributes,
    "VKicker": VKickerAttributes,
    "Wiggler": WigglerAttributes,
    "AC_Kicker": AC_KickerAttributes,
    "BeamBeam": BeamBeamAttributes,
    "Fiducial": FiducialAttributes,
    "Floor_Shift": Floor_ShiftAttributes,
    "GKicker": GKickerAttributes,
    "Thick_Multipole": Thick_MultipoleAttributes,
    "E_Gun": E_GunAttributes,
    "Overlay": OverlayAttributes,
    "Group": GroupAttributes,
    "Ramper": RamperAttributes,
    "Pipe": PipeAttributes,
    "Girder": GirderAttributes,
    "Photon_Fork": Photon_ForkAttributes,
    "Crystal": CrystalAttributes,
    "Photon_Init": Photon_InitAttributes,
    "Fork": ForkAttributes,
    "Multilayer_Mirror": Multilayer_MirrorAttributes,
    "Detector": DetectorAttributes,
    "Mask": MaskAttributes,
}

generalattributes_to_key: dict[type[pydantic.BaseModel], str] = {
    Beginning_EleAttributes: "Beginning_Ele",
    DriftAttributes: "Drift",
    LcavityAttributes: "Lcavity",
    MarkerAttributes: "Marker",
    ECollimatorAttributes: "ECollimator",
    RCollimatorAttributes: "RCollimator",
    Crab_CavityAttributes: "Crab_Cavity",
    PatchAttributes: "Patch",
    QuadrupoleAttributes: "Quadrupole",
    RFCavityAttributes: "RFCavity",
    TaylorAttributes: "Taylor",
    SBendAttributes: "SBend",
    EM_FieldAttributes: "EM_Field",
    SolenoidAttributes: "Solenoid",
    OctupoleAttributes: "Octupole",
    MatchAttributes: "Match",
    SextupoleAttributes: "Sextupole",
    MultipoleAttributes: "Multipole",
    ELSeparatorAttributes: "ELSeparator",
    AB_multipoleAttributes: "AB_multipole",
    HKickerAttributes: "HKicker",
    InstrumentAttributes: "Instrument",
    KickerAttributes: "Kicker",
    MonitorAttributes: "Monitor",
    Sad_MultAttributes: "Sad_Mult",
    Sol_QuadAttributes: "Sol_Quad",
    VKickerAttributes: "VKicker",
    WigglerAttributes: "Wiggler",
    AC_KickerAttributes: "AC_Kicker",
    BeamBeamAttributes: "BeamBeam",
    FiducialAttributes: "Fiducial",
    Floor_ShiftAttributes: "Floor_Shift",
    GKickerAttributes: "GKicker",
    Thick_MultipoleAttributes: "Thick_Multipole",
    E_GunAttributes: "E_Gun",
    OverlayAttributes: "Overlay",
    GroupAttributes: "Group",
    RamperAttributes: "Ramper",
    PipeAttributes: "Pipe",
    GirderAttributes: "Girder",
    Photon_ForkAttributes: "Photon_Fork",
    CrystalAttributes: "Crystal",
    Photon_InitAttributes: "Photon_Init",
    ForkAttributes: "Fork",
    Multilayer_MirrorAttributes: "Multilayer_Mirror",
    DetectorAttributes: "Detector",
    MaskAttributes: "Mask",
}
