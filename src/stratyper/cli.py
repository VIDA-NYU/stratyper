"""Command-line tools: ``stratyper`` and ``stratyper-llm-baseline``."""

import argparse
import os
import pickle

import yaml


def _load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(argv: list[str] | None = None) -> None:
    """Run StraTyper on a collection of CSV files, as set in a YAML config."""
    from .core import Stratyper

    parser = argparse.ArgumentParser(prog="stratyper", description=main.__doc__)
    parser.add_argument("--config", required=True, help="YAML configuration file (see config/stratyper.example.yaml).")
    parser.add_argument("--print", action="store_true", dest="print_progress", default=False,
                        help="Whether to print progress information during execution.")
    parser.add_argument("--evaluate", action="store_true", dest="evaluate",
                        help="Run LLM-Judge evaluation after completing StraTyper execution.")
    parser.add_argument("--restart-eval", "--restart_eval", action="store_true", dest="restart_eval",
                        help="Whether to restart the evaluation process from scratch, ignoring any existing evaluation results.")
    args = parser.parse_args(argv)
    config = _load_config(args.config)

    stratyper = Stratyper.from_config(config)
    stratyper.run(print_progress=args.print_progress)

    if args.evaluate:
        if args.print_progress:
            print('Starting Evaluation with LLM-as-a-Judge...')

        stratyper.load_columns_descriptions()
        eval_df = stratyper.evaluate(restart=args.restart_eval, store_dict=True)

        if args.print_progress:
            print('Evaluation Completed.')
            print(eval_df)

        eval_df.to_csv(os.path.join(config['results_path'], 'evaluation_results.csv'), index=False)


def baseline_main(argv: list[str] | None = None) -> None:
    """Run an LLM baseline for column type annotation, as set in a YAML config."""
    from .llm_inference import llm_cta_directory

    parser = argparse.ArgumentParser(prog="stratyper-llm-baseline", description=baseline_main.__doc__)
    parser.add_argument("--config", required=True, help="YAML configuration file (see config/llm_baseline.example.yaml).")
    parser.add_argument("-sp", "--store_path", "--store-path", dest="store_path", required=True,
                        help="Directory to store the annotations in.")
    args = parser.parse_args(argv)
    config = _load_config(args.config)

    results = llm_cta_directory(**config)

    mp_param = 'multiple_types_' if config.get('multiple_types', False) else ''
    ccta_param = '_type-reuse' if config.get('type_reuse', False) else ''

    filename = (f'cta_{config["prompt_type"]}_{config["api"]}_{config["model"].replace("/", "_")}_{config["coverage"]}_'
                f'{mp_param}rows_{config["number_of_rows"]}_temperature_{config["temperature"]}{ccta_param}.pickle')
    with open(os.path.join(args.store_path, filename), 'wb') as file:
        pickle.dump(results, file)
