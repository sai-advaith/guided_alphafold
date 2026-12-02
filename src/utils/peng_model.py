# This software, "guided_alphafold", © 2026, ETH Zurich, created by Advaith Maddipatla,
# Nadav Bojan Sellam, Meital Bojan, Volodymyr Masalitin, Sanketh Vedula, Paul Schanda,
# Ailie Marx, Alexander M. Bronstein, is licensed under the ETH Non-Commercial
# No-Distribution Licence (the "Licence"); you may not use this software except in
# compliance with the Licence. You may obtain a copy of the Licence text at:
# https://transfer.ethz.ch/researchers/noncommercial/ncnd-license.html

import torch
import numpy as np 
import os 

def _load_peng_element_scattering_factor_parameter_table():
    # TODO: do not use abolute path
    path = os.path.join(os.path.dirname(__file__), "peng1996_element_params.npy")
    atom_scattering_factor_params = np.load(path)
    return atom_scattering_factor_params# torch.tensor(atom_scattering_factor_params)

peng_element_scattering_factor_parameter_table = _load_peng_element_scattering_factor_parameter_table()

class ScatteringAttributes:
    def __init__(self, device):
        self.peng_element_scattering_factor_parameter_table = torch.from_numpy(
            _load_peng_element_scattering_factor_parameter_table()
        ).to(torch.float32).to(device=device)
        
    
    def __call__(self, atom_identities):
        return self.peng_element_scattering_factor_parameter_table[:, atom_identities]