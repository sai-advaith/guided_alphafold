# This software, "guided_alphafold", © 2026, ETH Zurich, created by Advaith Maddipatla,
# Nadav Bojan Sellam, Meital Bojan, Volodymyr Masalitin, Sanketh Vedula, Paul Schanda,
# Ailie Marx, Alexander M. Bronstein, is licensed under the ETH Non-Commercial
# No-Distribution Licence (the "Licence"); you may not use this software except in
# compliance with the Licence. You may obtain a copy of the Licence text at:
# https://transfer.ethz.ch/researchers/noncommercial/ncnd-license.html

from ..utils.openfold_violations.violations import find_structural_violations, get_atom14_positions
import torch
from biotite.structure import connect_via_residue_names
import numpy as np
import gemmi

class AbstractLossFunction:  
    def wandb_log(self, x_0_hat):
        pass

    def __call__(self, x_0_hat, time, structures=None, i=None):
        pass
    
    def post_optimization_step(self):
        pass

    def save_state(self, structures, folder_path, **kwargs):
        pass