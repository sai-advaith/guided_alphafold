# This software, "guided_alphafold", © 2026, ETH Zurich, created by Advaith Maddipatla,
# Nadav Bojan Sellam, Meital Bojan, Volodymyr Masalitin, Sanketh Vedula, Paul Schanda,
# Ailie Marx, Alexander M. Bronstein, is licensed under the ETH Non-Commercial
# No-Distribution Licence (the "Licence"); you may not use this software except in
# compliance with the Licence. You may obtain a copy of the Licence text at:
# https://transfer.ethz.ch/researchers/noncommercial/ncnd-license.html

import argparse
from experiment_manager import ExperimentManager
from src.metrics.density_metrics_processor import DensityMetricsProcessor
from src.utils.io import load_config
import os

from src.metrics.em_metrics import run_em_metrics
from src.utils.process_pipeline_inputs.preprocess_em_inputs import main as preprocess_em_inputs

def main():
    """
    Run structure fitting using EM data
    """
    parser = argparse.ArgumentParser(description='EM structure fitting pipeline')
    parser.add_argument('pdb_id', type=str, help='PDB ID for the protein structure')
    parser.add_argument('emdb_id', type=int, help='EMDB ID for the EM data') # For the esp map
    parser.add_argument('renumbered_file_path', type=str, help='Renumbered and reordered PDB file path')
    parser.add_argument('assembly_identifier', type=str, help='Assembly identifier')
    parser.add_argument('--phenix_setup_sh', type=str, default=None, help='Phenix setup shell script')
    parser.add_argument('--dihedrals_file', type=str, default=None, help='Dihedrals file path')
    parser.add_argument('--noe_restraints_file', type=str, default=None, help='NOE restraints file path')
    parser.add_argument('--noe_pdb_file', type=str, default=None, help='NOE PDB file path')
    parser.add_argument('--sequences', nargs='+', help='Sequences for each chain')
    parser.add_argument('--counts', nargs='+', type=int, help='Counts for each sequence')
    parser.add_argument('--sequence_types', nargs='+', help='Sequence types for each chain')
    parser.add_argument('--input_directory', type=str, default='pipeline_inputs', help='Directory where inputs will be loaded (default: pipeline_inputs)')
    parser.add_argument('--output_directory', type=str, default='pipeline_outputs', help='Directory where outputs will be saved (default: pipeline_outputs)')
    parser.add_argument('--wandb_key', type=str, default=None, help='wandb key')
    parser.add_argument('--wandb_project', type=str, default=None, help='wandb project name')
    parser.add_argument('--device', type=str, default='cuda:0', help='device')
    parser.add_argument(
        '--run-receipts',
        action='store_true',
        default=False,
        help='Write SHA-256 chained run receipts for post-hoc verification',
    )
    parser.add_argument(
        '--deterministic-mode',
        action='store_true',
        default=False,
        help='Stricter deterministic path + run receipts (seed_experiment still always runs)',
    )
    args = parser.parse_args()
    
    print(f"Running structure fitting for PDB: {args.pdb_id}, EMDB ID: {args.emdb_id}")

    assert args.phenix_setup_sh is not None, "Phenix setup shell script must be provided"
    assert len(args.sequences) == len(args.counts), "Sequences and counts must have the same length"
    assert len(args.sequence_types) == len(args.sequences), "Sequence types and sequences must have the same length"
    assert all(sequence_type in ["proteinChain", "rnaSequence", "dnaSequence"] for sequence_type in args.sequence_types), "Sequence types must be in [proteinChain, rnaSequence, dnaSequence]!"

    # Get the config file
    em_config_file_path = preprocess_em_inputs(args.pdb_id, args.sequences, args.counts, args.sequence_types, args.emdb_id, args.renumbered_file_path, args.assembly_identifier, args.input_directory, args.output_directory, args.wandb_key, args.wandb_project, args.dihedrals_file, args.noe_restraints_file, args.noe_pdb_file)

    # Loading the config file and merging it with the arguments
    config = load_config(em_config_file_path)

    # Seeding the experiment
    ExperimentManager.seed_experiment(config.general.seed)

    # Running the experiment
    pipeline = ExperimentManager(
        config,
        args.device,
        run_receipts=args.run_receipts or args.deterministic_mode,
        deterministic_mode=args.deterministic_mode,
    )
    pipeline.run()

    # Metrics (only one sample)
    guided_model_path = os.path.join(config.general.output_folder, config.protein.pdb_id, config.protein.assembly_identifier, "diffusion_process", f"{config.protein.pdb_id}_0.pdb")
    run_em_metrics(em_config_file_path, guided_model_path, args.phenix_setup_sh)

if __name__ == '__main__':
    main()