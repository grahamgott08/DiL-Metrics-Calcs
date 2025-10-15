from src import main

motec_data_file = r"C:\Users\ggott\OneDrive - LEGACY M.C\Testing\GT12\9-23-2025 Loudon\20250923_NCS_LOU_LMC42_DS_R01.ld"
sim_result_file = r"C:\Sim\Output\30 Loudon\Cold RM\30_83\25Lou_30_LOU_43_Track-05 - Race R1_25 LOU 30_83 HD RM.json"

main.process_dil_metrics(motec_data_file, sim_result_file)