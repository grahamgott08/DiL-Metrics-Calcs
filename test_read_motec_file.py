from TRDMotecConvert import readMotecFile
import json

motec_data = readMotecFile(r"C:\Users\ggott\OneDrive - LEGACY M.C\Testing\GT12\9-30-2025 Roval\20250930_NCS_CRC_LMCKG_DS_R01.ld")
header = motec_data["header"]
data = motec_data["data"]
