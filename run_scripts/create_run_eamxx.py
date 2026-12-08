#!/usr/bin/env python3
import datetime as dt
import json
import os
import shutil
import subprocess as sp
import sys
from pathlib import Path

COMPONENT_NAMES = ["ATM", "CPL", "OCN", "WAV", "GLC", "ICE", "ROF", "LND", "ESP", "IAC"]
# INIT_COND_FILE_TEMPLATE = "20210915.v2.ne4_oQU240.F2010.{}.{}.0003-{:02d}-01-00000.nc"
# 20231002.F2010.ne4_oQU240_init.elm.h0.0002-07.nc
# INIT_COND_FILE_TEMPLATE = "20231002.F2010.ne4_oQU240_init.{}.{}.0003-{:02d}-01-00000.nc"
INIT_COND_FILE_TEMPLATE = (
    "20240305.v3p0p0.F2010.ne4pg2_oQU480.chrysalis.{}.{}.0003-{:02d}-01-00000.nc"
)


def set_tasks(ninst, case_dir):
    ntasks = 64
    os.chdir(case_dir)
    # os.system(f"./xmlchange NTASKS={ninst}")
    os.system(f"./xmlchange --force NTASKS={ntasks}")
    # for comp in COMPONENT_NAMES:
    #     _out = sp.run(["./xmlquery", f"NTASKS_{comp}"], check=True, stdout=sp.PIPE)
    #     ntasks = int(_out.stdout.strip().split()[1])
    # os.system(f"./xmlchange NTASKS_{comp}={-ntasks * ninst}")
    # os.system(f"./xmlchange NTASKS_{comp}={-ninst}")
    # os.system(f"./xmlchange --force NTASKS=64")

    # if comp != "CPL":
    #     os.system(f"./xmlchange NINST_{comp}={ninst}")


def compute_run_wc(nmonths, spmd=8, wiggle=1.1):
    run_days = nmonths * 30
    total_time = dt.timedelta(seconds=(run_days * spmd) * wiggle)
    days = total_time.days
    hrs, rem = divmod(total_time.seconds, 3600)
    mins, secs = divmod(rem, 60)

    if secs > 0:
        mins += 1
    if days > 0:
        wall_clock_str = f"{days:02d}-{hrs:02d}:{mins:02d}:00"
    else:
        wall_clock_str = f"{hrs:02d}:{mins:02d}:00"

    return wall_clock_str


def duplicate_yaml_file(yaml_file, num_copies):
    """Duplicate a YAML file into multiple copies with four-digit suffixes."""

    if not os.path.isfile(yaml_file):
        raise FileNotFoundError(f"The file {yaml_file} does not exist.")

    for i in range(1, num_copies + 1):
        new_file = f"{yaml_file}_{i:04d}"
        shutil.copyfile(yaml_file, new_file)


def update_yaml_file(yaml_file, seed, pert_out):
    """Update YAML input and output files with perturbation details."""

    # Read the file content
    with open(yaml_file, "r", encoding="utf-8") as file:
        lines = file.readlines()

    if pert_out == "pert":
        found_seed = False
        found_output = False
        new_lines = []

        # Process each line
        for line in lines:
            if line.strip().startswith("perturbation_random_seed:"):
                # replace perturbation_random_seed: 0
                #    with perturbation_random_seed: {seed}
                new_lines.append(
                    line.replace(
                        "perturbation_random_seed: 0",
                        f"perturbation_random_seed: {seed}",
                    )
                )
                found_seed = True
            elif "monthly_average.yaml" in line.strip():
                # replace "monthly_average.yaml"
                #    with "monthly_average.yaml_{seed:04d}"
                new_lines.append(
                    line.replace(
                        "monthly_average.yaml", f"monthly_average.yaml_{seed:04d}"
                    )
                )
                found_output = True
            else:
                new_lines.append(line)

        if not found_seed:
            raise ValueError(f"'perturbation_random_seed' NOT in {yaml_file}")
        if not found_output:
            raise ValueError(f"'monthly_average.yaml' NOT in {yaml_file}")

        # Write back to file
        with open(yaml_file, "w", encoding="utf-8") as file:
            file.writelines(new_lines)

    elif pert_out == "out":
        # Track if we found and updated required fields
        found_prefix = False

        new_lines = []
        # Process each line
        for line in lines:
            if line.strip().startswith("filename_prefix:"):
                # replace ".scream" with ".scream_{seed:04d}"
                new_lines.append(line.replace(".scream", f".scream_{seed:04d}"))
                found_prefix = True
            else:
                new_lines.append(line)

        if not found_prefix:
            raise ValueError(f"Couldn't find 'filename_prefix' in {yaml_file}")

        # Write the new lines back to file
        with open(yaml_file, "w", encoding="utf-8") as file:
            file.writelines(new_lines)


def main(build_case=False, run_case=False):
    # model_component = "eamxx"
    stop_option = "nmonths"
    total_sim = 1  # stop_options
    n_resub = 0

    if n_resub != 0:
        sim_length = total_sim // n_resub
    else:
        sim_length = total_sim

    # Load a shorted list of output variables
    output_vars = json.load(open("new_vars.json", "r"))
    # Surround variable names in single quotes (e.g. T -> 'T')
    output_vars = [f"'{_var}'" for _var in output_vars["default"]]
    output_root = Path("/lcrc/group/e3sm/ac.mkelleher/scratch/chrys/eamxx-perturb")

    ninst = 30
    compset = "F2010-SCREAMv1"
    grid = "ne4pg2_ne4pg2"
    mach = "chrysalis"
    # mach = "anvil"
    # nhtfrq = 1
    compiler = "intel"
    today = dt.datetime.now().strftime("%Y-%m-%d")
    # branch = "maint-3.2"
    branch = "master"
    # plim = 1e-10

    # zmconv_c0 = 0.0022
    # zmconv_str = f"{zmconv_c0:.05f}".replace('.', 'p')
    # clubb_c1 = 2.424
    # clubb_c1_str = f"{clubb_c1:.04f}".replace('.', 'p')
    # param_name = "effgw_oro"
    param_name = "ctl"
    # param_val = 0.37875
    # param_str = f"{param_val:.04f}".replace(".", "p")
    # case = f"{today}.{compset}.{grid}.dtcl_{param_name}_{param_str}_n{ninst:04d}"
    case = f"{today}.{compset}.{grid}.mvks_{param_name}_{branch}_n{ninst:04d}"
    # case = f"{today}.{compset}.{grid}.dtcl_zmconv_c0_{zmconv_str}_n{ninst:04d}"
    # case = f"{today}.{compset}.{grid}.dtcl_pertlim_{plim}_n{ninst:04d}"
    print(f"{'#' * 40}\nCREATING CASE:\n{case}\n{'#' * 40}")

    mon_avg_template = Path(os.getcwd(), "monthly_average_template.yaml")
    user_nl_templates = [
        Path(os.getcwd(), f"user_nl_{comp}") for comp in ["elm", "cice"]
    ]
    # case_dir = Path(os.getcwd(), case)
    case_dir = Path(output_root, case)
    run_dir = Path(output_root, case, "run")

    cime_scripts_dir = Path(
        os.environ["HOME"], "baseline", branch, "E3SM", "cime", "scripts"
    )
    # wall_clock_request = compute_run_wc(total_sim)

    create_script = [
        str(Path(cime_scripts_dir, "create_newcase")),
        f"--compset {compset}",
        f"--res {grid}",
        "--walltime 00:40:00",
        f"--case {output_root}/{case}",
        f"--machine {mach}",
        f"--ninst {ninst}",
        "--multi-driver",
        f"--compiler {compiler}",
        f"--output-root {output_root}",
    ]
    if ninst > 1:
        create_script.append("--driver mct")

    print(f"{'*' * 20}CREATING CASE{'*' * 20}")
    print(" ".join(create_script))

    os.system(" ".join(create_script))
    os.chdir(case_dir)

    os.system("./xmlchange RUN_STARTDATE=2010-01-01")

    # Set-up the case, creates the atmchange script
    os.system("./case.setup")

    # Copy template to the casedir/run/data directory, update with the casename
    _monavg_file = Path(f"{run_dir}/data/monthly_average.yaml")
    shutil.copy(mon_avg_template, _monavg_file)
    os.system(f"sed -i 's/CASENAME/{case}/g' {_monavg_file}")

    # Set the output file
    os.system(f"./atmchange -b output_yaml_files='{_monavg_file}'")

    # Perturb the initial conditions
    os.system("./atmchange -b initial_conditions::perturbed_fields='T_mid'")

    # Re-setup the case, gets the new changed values
    os.system("./case.setup")

    # duplicate the yaml files ninst times
    # user_nl_files = [Path("user"]
    for _template in user_nl_templates:
        shutil.copy(_template, run_dir.parent)
        duplicate_yaml_file(Path(run_dir.parent, _template.name), ninst)

    duplicate_yaml_file(f"{run_dir}/data/scream_input.yaml", ninst)
    duplicate_yaml_file(f"{run_dir}/data/monthly_average.yaml", ninst)
    # Let's update the perturbation properties inside the yaml files
    # this handles unique seeds and unique output files manually
    for iinst in range(1, ninst + 1):
        yaml_file = f"{run_dir}/data/scream_input.yaml_{iinst:04d}"
        out_file = f"{run_dir}/data/monthly_average.yaml_{iinst:04d}"

        update_yaml_file(yaml_file, iinst, "pert")
        update_yaml_file(out_file, iinst, "out")

    # Generate user namelists to modify parameters for each ensemble member
    # for iinst in range(1, ninst + 1):
    #     with (
    #         open(
    #             "user_nl_{}_{:04d}".format(model_component, iinst), "w"
    #         ) as nl_atm_file,
    #         open("user_nl_{}_{:04d}".format("elm", iinst), "w") as nl_lnd_file,
    #     ):
    #         fatm_in = Path(
    #             csmdata_atm,
    #             INIT_COND_FILE_TEMPLATE.format("eam", "i", 1),
    #         )
    #         flnd_in = Path(
    #             csmdata_lnd,
    #             INIT_COND_FILE_TEMPLATE.format("elm", "r", 1),
    #         )

    #         nl_atm_file.write("ncdata  = '{}' \n".format(fatm_in))
    #         nl_lnd_file.write("finidat = '{}' \n".format(flnd_in))

    #         nl_atm_file.write("new_random = .true.\n")
    #         nl_atm_file.write(f"pertlim = {plim}\n")
    #         nl_atm_file.write("seed_custom = {}\n".format(iinst))
    #         nl_atm_file.write("seed_clock = .true.\n")

    #         if nhtfrq is not None:
    #             nl_atm_file.write(f"nhtfrq = {nhtfrq}\n")
    #             nl_atm_file.write("avgflag_pertape = 'I'\n")
    #             nl_atm_file.write("mfilt = 400\n")

    #         # nl_atm_file.write(f"fincl1 = {', '.join(output_vars)}\n")
    #         # nl_atm_file.write("empty_htapes = .true.\n")
    #         # if param_name != "ctl":
    #         if "ctl" not in param_name:
    #             nl_atm_file.write(f"{param_name} = {param_val}\n")
    #         # nl_atm_file.write(f"clubb_c1 = {clubb_c1}\n")
    #         # nl_atm_file.write(f"zmconv_c0_ocn = {zmconv_c0}\n")
    #         # nl_atm_file.write(f"zmconv_c0_lnd = {zmconv_c0}")

    set_tasks(ninst, case_dir)
    os.system("./case.setup --reset")
    print(f"{'*' * 20} PREVIEW {'*' * 20}")
    os.system("./preview_run")
    print("*" * 49)

    if n_resub > 0:
        os.system(f"./xmlchange RESUBMIT={n_resub}")

    os.system(f"./xmlchange STOP_N={sim_length}")
    os.system(f"./xmlchange STOP_OPTION={stop_option}")
    os.system("./xmlchange REST_N=1")
    os.system("./xmlchange REST_OPTION=nmonths")
    os.system("./xmlquery GMAKE_J")
    os.system("./xmlchange GMAKE_J=64")
    os.system("./preview_namelists")

    try:
        sp.run("./check_input_data", check=True)
    except sp.CalledProcessError:
        print("MISSING INPUT DATA")
        sys.exit(1)

    if build_case:
        sp.run("./case.build", check=True)

    if build_case and run_case:
        sp.run("./case.submit", check=True)


if __name__ == "__main__":
    main(True, False)
