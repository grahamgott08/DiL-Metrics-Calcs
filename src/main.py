from TRDMotecConvert import readMotecFile
import json

from src.metrics import calculations
from src.metrics.calculations import Segment

def process_dil_metrics(motec_output_file: str, sim_result_file: str):
    # Load Motec data and a sim result for metadata
    try:
        motec_data = readMotecFile(motec_output_file)
    except Exception as e:
        print("Exception occurred while attempting to load the MoTeC data:\n")
        print(e)

    lap_time_stamps = calculations.find_lap_time_stamps(motec_data['header']['laps'])

    try: 
        with open(sim_result_file) as f_obj:
            sim_result = json.load(f_obj)
    except Exception as e:
        print("Exception occurred while loading the sim result json file:\n")
        print(e)

    if 'experiment' in sim_result:
        if 'segments' in sim_result['experiment']:            
            # Create a list of segment objects. Relying on the user to add the full lap segment to the sim config.
            segments = None # Initialize segments as None in case data isn't there to support them
            if 'lap_distance_ref' in motec_data['data']:
                segments = []

                for seg in sim_result['experiment']['segments']:
                    s = Segment(seg)
                    s.find_time_stamps(motec_data['data']['Lap_Distance_rFPro'], lap_time_stamps)
                    segments.append(s)
            else:
                print('No lap_distance_ref channel contaned in Motec data.')
                return
        else:
            print('No segment information contained in sim result experiment metadata.')
            return
    else: 
        print('No experiment metadata contained in sim result.')
        return
        
    
    metrics = {}
    lmc_metrics = {}
    calcs = calculations.Calculations(motec_data['data'], metrics, lmc_metrics, segments)

    # First add LMC channels so they're available for basic metrics
    calcs.saturation_balance_channels()
    calcs.brake_bias_channels()
    calcs.tire_slip_split_channels()
    calcs.wheel_rate_channels()
    calcs.tire_slip_power_channels()
    calcs.stability_index_simple_channel()
    calcs.compute_basic_metrics()
    calcs.compute_work_metrics()
    # calc.compute_grip_metrics()
    # calc.compute_impulse_metrics()
    # calc.compute_psd_metrics()
    # calc.compute_tire_slip_energy_metrics()
    # calc.compute_sector_times()


    # Summary dict to match TRD format
    summary = {'lap_times': motec_data['header']['laps'][1:-1]}

    # Write the metrics file
    metrics_output = {'channels': metrics, 'lmc_metrics': lmc_metrics, 'summary': summary, 'vehicle': sim_result['vehicle']}
    metrics_file = motec_output_file.replace('.ld', '_METRICS.json')
    with open(metrics_file, 'w') as f_obj:
        json.dump(metrics_output, f_obj)