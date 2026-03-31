import numpy
import math
from scipy import signal, fft

corners = ['lf', 'rf', 'lr', 'rr']
in2m = 0.0254
lbf2N = 4.4482
G = 32.174
mph_2_ft_s = 5280 / 3600
in2ft = 1 / 12
deg2rad = math.pi / 180


def find_lap_time_stamps(lap_times: list):
    # Start by finding the running time stamp for each lap start
    lap_start_times = [lap_times[0]]

    # Include the start of the in lap. This will be used to bound the last lap in a later step.
    for l in lap_times[1:]:
        lap_start_times.append(l + lap_start_times[-1])

    return lap_start_times

class Segment:
    def __init__(self, segment_metadata: dict = None):
        """Initialize the Segment class"""
        self.begin = 0
        self.end = 0
        self.label = ''
        self.loc = ''
        self.start_times = []
        self.end_times = []

        if not segment_metadata is None:
            self.begin = segment_metadata.get('begin', 0)
            self.end = segment_metadata.get('end', 0)
            self.label = segment_metadata.get('label', '')
            self.loc = segment_metadata.get('loc', '')

    def find_time_stamps(self, Lap_Distance_rFPro: dict, lap_time_stamps: list):
        """Find the time stamps in the data set that correspond to the segment gates for timed laps"""
        
        # Start by generating a time vector for the lap_distance_ref channel
        rate = Lap_Distance_rFPro['rate']
        time_step = 1 / rate
        distance = numpy.array(Lap_Distance_rFPro['data'])
        num_points = numpy.shape(distance)[0]
        time_vector = numpy.arange(0, num_points * time_step, time_step)

        self.start_times = [] # Clear start and end times in case this gets called a second time
        self.end_times = []

        # Find the segment start and end time for each lap
        for i in range(len(lap_time_stamps) - 2):
            indices = numpy.where((time_vector >= lap_time_stamps[i]) & (time_vector < lap_time_stamps[i + 1]))
            time = time_vector[indices]
            dist = distance[indices]
            if self.begin < self.end:
                self.start_times.append(numpy.min(time[numpy.where((dist >= self.begin) & (dist < self.end))]))
                self.end_times.append(numpy.max(time[numpy.where((dist >= self.begin) & (dist < self.end))]))
            elif self.begin > self.end:
                # Front straight segment starting before S/F line.
                # Because we have continuous data, can grab the front straight from the previous lap. Have to be careful with
                # the out lap because the Lap_Distance_rFPro channel starts at 0 and is not actually the distance from the S/F
                # line.
                if i > 0:
                    # Find the time at the segment start (off last turn of previous lap)
                    previous_lap_indices = numpy.where((time_vector >= lap_time_stamps[i - 1]) & (time_vector < lap_time_stamps[i]))
                    prev_lap_time = time_vector[previous_lap_indices]
                    prev_lap_dist = distance[previous_lap_indices]

                    # Logic to handle beacons being a couple points off the lap distance reset. Getting a couple points from
                    # prevous lap included with each lap when breaking up by lap times in file header.
                    closest_to_end_gate = numpy.min(prev_lap_dist[numpy.where((prev_lap_dist >= self.begin))])
                    self.start_times.append(prev_lap_time[numpy.where((prev_lap_dist == closest_to_end_gate))])
                else:
                    # Start at the S/F line if this is the first timed lap
                    self.start_times.append(numpy.min(time))

                # Find the end of the front straight segment
                self.end_times.append(numpy.max(time[numpy.where((dist < self.end))]))

class Calculations:
    def __init__(self, data: dict, metrics: dict, lmc_metrics: dict, segments: list):
        """Initialize the Calculations class."""
        self.data = data
        self.metrics = metrics
        self.lmc_metrics = lmc_metrics
        self.segments = segments
        self.segment_indices = {} # Dict to store segment indices for varying sample rates

    def saturation_balance_channels(self):
        # Lateral saturation balance from TRD weighted axle saturations. Uses "AVL method" saturation calculation where
        # individual tire saturation is weighted by its normal load. These channels are present for eLap and ride model.
        if 'axleSatLat_front' in self.data and 'axleSatLat_rear' in self.data:
            # We shouldn't have to worry about the axleSatLat channels having different rates, so not checking here. 
            axleSatLat_front = numpy.array(self.data['axleSatLat_front']['data'])
            axleSatLat_rear = numpy.array(self.data['axleSatLat_rear']['data'])
            saturation_balance_trd = 100 * numpy.divide(axleSatLat_front, axleSatLat_rear, out=numpy.zeros_like(axleSatLat_front, dtype=float), where=axleSatLat_rear != 0)
            
            # Apply some limits to prevent blowing up plot scaling.
            saturation_balance_trd = numpy.maximum(numpy.minimum(saturation_balance_trd, 150), 50)
            self.data['lateral_sat_bal_trd_lmc'] = {'units': '%', 'rate': self.data['axleSatLat_front']['rate']}
            self.data['lateral_sat_bal_trd_lmc']['data'] = saturation_balance_trd.tolist()

            percent_understeer_trd = saturation_balance_trd - 100
            self.data['pct_understeer_trd_lmc'] = {'units': '%', 'rate': self.data['axleSatLat_front']['rate']}
            self.data['pct_understeer_trd_lmc']['data'] = percent_understeer_trd.tolist()

        if 'avl_axle_sat_combined_front' in self.data and 'avl_axle_sat_combined_rear' in self.data:
            avl_axle_sat_combined_front = numpy.array(self.data['avl_axle_sat_combined_front']['data'])
            avl_axle_sat_combined_rear = numpy.array(self.data['avl_axle_sat_combined_rear']['data'])
            saturation_balance_avl = 100 * numpy.divide(avl_axle_sat_combined_front, avl_axle_sat_combined_rear, 
                                                        out=numpy.zeros_like(avl_axle_sat_combined_front, dtype=float), where=avl_axle_sat_combined_rear != 0)
            
            # Apply some limits to prevent blowing up plot scaling.
            saturation_balance_avl = numpy.maximum(numpy.minimum(saturation_balance_avl, 150), 50)
            self.data['combined_sat_bal_avl_lmc'] = {'units': '%', 'rate': self.data['avl_axle_sat_combined_front']['rate']}
            self.data['combined_sat_bal_avl_lmc']['data'] = saturation_balance_avl.tolist()

            percent_understeer_avl = saturation_balance_avl - 100
            self.data['pct_understeer_avl_lmc'] = {'units': '%', 'rate': self.data['avl_axle_sat_combined_front']['rate']}
            self.data['pct_understeer_avl_lmc']['data'] = percent_understeer_avl.tolist()

    def brake_bias_channels(self):
        if 'brake_rotor_torque_lf' in self.data and 'brake_rotor_torque_rf' in self.data \
            and 'brake_rotor_torque_lr' in self.data and 'brake_rotor_torque_rr' in self.data:

            brake_rotor_torque_lf = numpy.array(self.data['brake_rotor_torque_lf']['data'])
            brake_rotor_torque_rf = numpy.array(self.data['brake_rotor_torque_rf']['data'])
            brake_rotor_torque_lr = numpy.array(self.data['brake_rotor_torque_lr']['data'])
            brake_rotor_torque_rr = numpy.array(self.data['brake_rotor_torque_rr']['data'])

            brake_torque_total = brake_rotor_torque_lf + brake_rotor_torque_rf + brake_rotor_torque_lr + brake_rotor_torque_rr

            brake_torque_front = brake_rotor_torque_lf + brake_rotor_torque_rf
            brake_torque_percent_front = 100 * numpy.divide(brake_torque_front, brake_torque_total, 
                                                            out=numpy.zeros_like(brake_torque_front, dtype=float), 
                                                            where=brake_torque_total!=0)

            brake_torque_left = brake_rotor_torque_lf + brake_rotor_torque_lr
            brake_torque_percent_left = 100 * numpy.divide(brake_torque_left, brake_torque_total, 
                                                            out=numpy.zeros_like(brake_torque_left, dtype=float), 
                                                            where=brake_torque_total!=0)

            self.data['brake_torque_percent_front_lmc'] = {'units': '%', 'rate': self.data['brake_rotor_torque_lf']['rate']}
            self.data['brake_torque_percent_front_lmc']['data'] = brake_torque_percent_front.tolist()

            self.data['brake_torque_percent_left_lmc'] = {'units': '%', 'rate': self.data['brake_rotor_torque_lf']['rate']}
            self.data['brake_torque_percent_left_lmc']['data'] = brake_torque_percent_left.tolist()

    def tire_slip_split_channels(self):
        if 'tire_slip_angle_relax_lf' in self.data and 'tire_slip_angle_relax_rf' in self.data:
            tire_slip_angle_relax_lf = numpy.array(self.data['tire_slip_angle_relax_lf']['data'])
            tire_slip_angle_relax_rf = numpy.array(self.data['tire_slip_angle_relax_rf']['data'])
            tire_slip_split_front = tire_slip_angle_relax_lf - tire_slip_angle_relax_rf
            self.data['tire_slip_angle_split_front_lmc'] = {'units': 'deg', 'rate': self.data['tire_slip_angle_relax_lf']['rate']}
            self.data['tire_slip_angle_split_front_lmc']['data'] = tire_slip_split_front.tolist()

        if 'tire_slip_angle_relax_lr' in self.data and 'tire_slip_angle_relax_rr' in self.data:
            tire_slip_angle_relax_lr = numpy.array(self.data['tire_slip_angle_relax_lr']['data'])
            tire_slip_angle_relax_rr = numpy.array(self.data['tire_slip_angle_relax_rr']['data'])
            tire_slip_split_rear = tire_slip_angle_relax_lr - tire_slip_angle_relax_rr
            self.data['tire_slip_angle_split_rear_lmc'] = {'units': 'deg', 'rate': self.data['tire_slip_angle_relax_lr']['rate']}
            self.data['tire_slip_angle_split_rear_lmc']['data'] = tire_slip_split_rear.tolist()

    def wheel_rate_channels(self):
        # Code is here, but no corner wheel rate channels are present in the simulator data as of 10/30/2025
        # Next thing would be to use vehicle metadata from sim file to generate the motion ratio and effective spring rates to 
        # transfer to the wheel center.
        if 'inst_wheel_rate_bumpstop_and_spring_lf' in self.data and 'inst_wheel_rate_bumpstop_and_spring_rf' in self.data \
            and 'inst_wheel_rate_bumpstop_and_spring_lr' in self.data and 'inst_wheel_rate_bumpstop_and_spring_rr' in self.data:

            inst_wheel_rate_bumpstop_and_spring_lf = numpy.array(self.data['inst_wheel_rate_bumpstop_and_spring_lf']['data'])
            inst_wheel_rate_bumpstop_and_spring_rf = numpy.array(self.data['inst_wheel_rate_bumpstop_and_spring_rf']['data'])
            inst_wheel_rate_bumpstop_and_spring_lr = numpy.array(self.data['inst_wheel_rate_bumpstop_and_spring_lr']['data'])
            inst_wheel_rate_bumpstop_and_spring_rr = numpy.array(self.data['inst_wheel_rate_bumpstop_and_spring_rr']['data'])

            inst_wheel_rate_bumpstop_and_spring_front = inst_wheel_rate_bumpstop_and_spring_lf + inst_wheel_rate_bumpstop_and_spring_rf
            inst_wheel_rate_bumpstop_and_spring_rear = inst_wheel_rate_bumpstop_and_spring_lr + inst_wheel_rate_bumpstop_and_spring_rr
            inst_wheel_rate_bumpstop_and_spring_cross = inst_wheel_rate_bumpstop_and_spring_rf + inst_wheel_rate_bumpstop_and_spring_lr
            inst_wheel_rate_bumpstop_and_spring_total = inst_wheel_rate_bumpstop_and_spring_front + inst_wheel_rate_bumpstop_and_spring_rear

            self.data['inst_wheel_rate_bumpstop_and_spring_front_lmc'] = {'units': 'lbf/in', 'rate': self.data['inst_wheel_rate_bumpstop_and_spring_lf']['rate']}
            self.data['inst_wheel_rate_bumpstop_and_spring_front_lmc']['data'] = inst_wheel_rate_bumpstop_and_spring_front.tolist()

            self.data['inst_wheel_rate_bumpstop_and_spring_rear_lmc'] = {'units': 'lbf/in', 'rate': self.data['inst_wheel_rate_bumpstop_and_spring_lr']['rate']}
            self.data['inst_wheel_rate_bumpstop_and_spring_rear_lmc']['data'] = inst_wheel_rate_bumpstop_and_spring_rear.tolist()

            self.data['inst_wheel_rate_bumpstop_and_spring_cross_lmc'] = {'units': 'lbf/in', 'rate': self.data['inst_wheel_rate_bumpstop_and_spring_lr']['rate']}
            self.data['inst_wheel_rate_bumpstop_and_spring_cross_lmc']['data'] = inst_wheel_rate_bumpstop_and_spring_cross.tolist()

            self.data['inst_wheel_rate_bumpstop_and_spring_total_lmc'] = {'units': 'lbf/in', 'rate': self.data['inst_wheel_rate_bumpstop_and_spring_lf']['rate']}
            self.data['inst_wheel_rate_bumpstop_and_spring_total_lmc']['data'] = inst_wheel_rate_bumpstop_and_spring_total.tolist()

    def tire_slip_power_channels(self):
        for corner in corners:
            self.compute_tire_slip_power(corner)

    def compute_tire_slip_power(self, corner: str):        
        if 'tire_lateral_force_' + corner in self.data and 'tire_vel_sy_' + corner in self.data:
            tire_lateral_force = lbf2N * numpy.array(self.data['tire_lateral_force_' + corner]['data'])
            tire_vel_sy = in2m * numpy.array(self.data['tire_vel_sy_' + corner]['data'])
            tire_lateral_slip_power = numpy.abs(tire_lateral_force * tire_vel_sy)
            self.data['tire_lateral_slip_power_' + corner + '_lmc'] = {'units': 'W', 'rate': self.data['tire_lateral_force_' + corner]['rate']}
            self.data['tire_lateral_slip_power_' + corner + '_lmc']['data'] = tire_lateral_slip_power.tolist()

            # Nested if statement on purpose. Unlikely that we would get one set of channels and not the other, just preventing a crash
            # if something is missing. 
            if 'tire_longitudinal_force_' + corner in self.data and 'tire_vel_sx_' + corner in self.data:
                tire_longitudinal_force = lbf2N * numpy.array(self.data['tire_longitudinal_force_' + corner]['data'])
                tire_vel_sx = in2m * numpy.array(self.data['tire_vel_sx_' + corner]['data'])
                tire_longitudinal_slip_power = numpy.abs(tire_longitudinal_force * tire_vel_sx)
                self.data['tire_longitudinal_slip_power_' + corner + '_lmc'] = {'units': 'W', 'rate': self.data['tire_longitudinal_force_' + corner]['rate']}
                self.data['tire_longitudinal_slip_power_' + corner + '_lmc']['data'] = tire_longitudinal_slip_power.tolist()

                tire_total_slip_power = tire_lateral_slip_power + tire_longitudinal_slip_power
                self.data['tire_total_slip_power_' + corner + '_lmc'] = {'units': 'W', 'rate': self.data['tire_longitudinal_force_' + corner]['rate']}
                self.data['tire_total_slip_power_' + corner + '_lmc']['data'] = tire_total_slip_power.tolist()

    def stability_index_simple_channel(self):
        # Calculate simple stability index to overlay with simulator data
        # DiL post-processing does not include full stability index calculation. Lacking derviatives of aero yaw moment and tire aligning moment.

        # DiL does not output mass_sprung and mass_unsprung like eLap/RM. 
        # Use constant 3740 for total weight for stability index calculation
        total_vehicle_weight = 3740
        
        if 'chassis_vel_road' in self.data:
            chassis_vel_road = numpy.array(self.data['chassis_vel_road']['data'])
            chassis_vel_road_ft_s = mph_2_ft_s * chassis_vel_road

            if 'wheel_center_x_position_lf' in self.data and 'wheel_center_x_position_rf' in self.data and \
                'wheel_center_x_position_lr' in self.data and 'wheel_center_x_position_rr' in self.data:

                wheel_center_x_position_lf = numpy.array(self.data['wheel_center_x_position_lf']['data'])
                wheel_center_x_position_rf = numpy.array(self.data['wheel_center_x_position_rf']['data'])
                wheel_center_x_position_lr = numpy.array(self.data['wheel_center_x_position_lr']['data'])
                wheel_center_x_position_rr = numpy.array(self.data['wheel_center_x_position_rr']['data'])

                wheelbase = in2ft * ((wheel_center_x_position_lr + wheel_center_x_position_rr) / 2 -
                                        (wheel_center_x_position_lf + wheel_center_x_position_rf) / 2)

                if 'tire_lateral_stiffness_lf' in self.data and 'tire_lateral_stiffness_rf' in self.data and \
                    'tire_lateral_stiffness_lr' in self.data and 'tire_lateral_stiffness_rr' in self.data:

                    tire_lateral_stiffness_lf = numpy.array(self.data['tire_lateral_stiffness_lf']['data'])
                    tire_lateral_stiffness_rf = numpy.array(self.data['tire_lateral_stiffness_rf']['data'])
                    tire_lateral_stiffness_lr = numpy.array(self.data['tire_lateral_stiffness_lr']['data'])
                    tire_lateral_stiffness_rr = numpy.array(self.data['tire_lateral_stiffness_rr']['data'])

                    tire_lateral_stiffness_front = tire_lateral_stiffness_lf + tire_lateral_stiffness_rf
                    tire_lateral_stiffness_rear = tire_lateral_stiffness_lr + tire_lateral_stiffness_rr

                    y_beta = (tire_lateral_stiffness_front + tire_lateral_stiffness_rear) / deg2rad
                    
                    if 'vehicle_position_cg_x' in self.data:
                        vehicle_position_cg_x = numpy.array(self.data['vehicle_position_cg_x']['data'])
                        a_cg = in2ft * (vehicle_position_cg_x - (wheel_center_x_position_lf + wheel_center_x_position_rf) / 2)
                        b_cg = in2ft * ((wheel_center_x_position_lr + wheel_center_x_position_rr) / 2 - vehicle_position_cg_x)
                        n_beta = (a_cg * tire_lateral_stiffness_front - b_cg * tire_lateral_stiffness_rear) / deg2rad
                        n_r = (1 / numpy.maximum(chassis_vel_road_ft_s, 1)) * (a_cg ** 2 * tire_lateral_stiffness_front +
                                                                                b_cg ** 2 * tire_lateral_stiffness_rear) / deg2rad
                        
                        stability_index_simple = -100 * (total_vehicle_weight / numpy.minimum(y_beta, -500) * n_beta + G / numpy.maximum(chassis_vel_road_ft_s, 1) * n_r) \
                            / (total_vehicle_weight * wheelbase)
                        self.data['stability_index_simple_lmc'] = {'units': '', 'rate': self.data['tire_lateral_stiffness_lf']['rate']}
                        self.data['stability_index_simple_lmc']['data'] = stability_index_simple.tolist()

    def compute_basic_metrics(self):
        for c in self.data:
            self.metrics[c] = {'max': {}, 'mean': {}, 'min': {}, 'stddev': {}}

            # See if sample rate has already had segment indices determined. If not, create it.
            rate_string = str(self.data[c]['rate'])
            if not str(rate_string) in self.segment_indices:
                self.segment_indices[rate_string] = {}
                # Create a time vector for the sample rate
                rate = self.data[c]['rate']
                time_step = 1 / rate
                num_points = numpy.shape(self.data[c]['data'])[0]
                time_vector = numpy.arange(0, num_points * time_step, time_step)

                # Now go segment by segment and find the indices that correspond to the start/end time stamps
                for s in self.segments:
                    self.segment_indices[rate_string][s.label] = []
                    for t in range(len(s.start_times)):
                        self.segment_indices[rate_string][s.label].append(numpy.where((time_vector >= s.start_times[t]) 
                                                                         & (time_vector < s.end_times[t])))

            # Compute basic metrics for each segment by lap
            data_array = numpy.array(self.data[c]['data'])
            for s in self.segment_indices[rate_string]:
                self.metrics[c]['max'][s] = []
                self.metrics[c]['mean'][s] = []
                self.metrics[c]['min'][s] = []
                self.metrics[c]['stddev'][s] = []
                
                for i in self.segment_indices[rate_string][s]:
                    self.metrics[c]['max'][s].append(numpy.max(data_array[i]))
                    self.metrics[c]['mean'][s].append(numpy.mean(data_array[i]))
                    self.metrics[c]['min'][s].append(numpy.min(data_array[i]))
                    self.metrics[c]['stddev'][s].append(numpy.std(data_array[i]))

    def compute_integral_for_segments(self, signal, time, sample_rate):
        metric = {}
        rate_string = str(sample_rate)

        for s in self.segment_indices[rate_string]:
            metric[s] = []
            for i in self.segment_indices[rate_string][s]:          
                metric[s].append(numpy.trapezoid(signal[i], time[i]))
            
        return metric

    def create_array_and_time_vector(self, channel):
        rate = channel['rate']
        time_step = 1 / rate
        channel_array = numpy.array(channel['data'])
        time_vector = numpy.arange(0, numpy.shape(channel_array)[0] * time_step, time_step)
        return channel_array, time_vector

    def compute_work_metrics(self):
        for corner in corners:
            # Start by adding tire vertical power channel
            # Checking for channel existence as this goes on
            # Pull out time signal, used multiple places
            if 'tire_squish_' + corner in self.data:
                # Tire deflection velocity (m/s)
                tire_squish, time_vector = self.create_array_and_time_vector(self.data['tire_squish_' + corner])
                tire_squish_velocity = numpy.gradient(tire_squish * in2m, time_vector)

                # Assuming the tire squish and tire vertical force channels are sampled at the same rate
                if 'tire_vertical_force_' + corner in self.data:
                    # Tire vertical power (W)
                    tire_vertical_power = numpy.abs(numpy.array(self.data['tire_vertical_force_' + corner]['data']) * lbf2N * tire_squish_velocity)                        
                    
                    # Tire work for each segment via numerical integration (J)
                    self.lmc_metrics['tire_vertical_work_' + corner] = self.compute_integral_for_segments(tire_vertical_power, time_vector, self.data['tire_squish_' + corner]['rate'])

            # Spring and damper work
            if 'shock_vel_' + corner in self.data and 'shock_eyelet_force_' + corner in self.data:
                shock_vel, time_vector = self.create_array_and_time_vector(self.data['shock_vel_' + corner])
                shock_vel *= in2m
                shock_eyelet_force = lbf2N * numpy.array(self.data['shock_eyelet_force_' + corner]['data'])

                # Assuming velocity and eyelet force are sampled at the same rate
                spring_and_damper_power = numpy.abs(shock_vel * shock_eyelet_force)
                self.lmc_metrics['spring_and_damper_work_' + corner] = self.compute_integral_for_segments(spring_and_damper_power, time_vector, self.data['shock_vel_' + corner]['rate'])

                # Suspension work
                # Motion ratio is not in the DiL data sets at present...leaving calculation in place
                if 'shock_motion_ratio_' + corner in self.data:
                    # Use motion ratio to find the vertical velocity of the wheel center (m/s)
                    shock_motion_ratio = numpy.array(self.data['shock_motion_ratio_' + corner]['data'])
                    
                    # Assuming the shock velocity and motion ratio are sampled at the same rate
                    wheel_center_velocity = in2m * numpy.array(self.data['shock_vel_' + corner]['data']) / shock_motion_ratio
                    
                    # Assuming the shock velocity and eyelet force are sampled at the same rate
                    if 'shock_eyelet_force_' + corner in self.data:
                        # Use motion ratio to translate eyelet force to wheel center
                        suspension_force_at_wc = lbf2N * numpy.array(self.data['shock_eyelet_force_' + corner]['data']) / shock_motion_ratio
                        suspension_power = numpy.abs(wheel_center_velocity * suspension_force_at_wc)

                        # Suspension work for each segment via numerical integration (J)
                        self.lmc_metrics['suspension_work_' + corner] = self.compute_integral_for_segments(suspension_power, time_vector, self.data['shock_eyelet_force_' + corner]['rate'])

                        if 'tire_vertical_work_' + corner in self.lmc_metrics:
                            self.lmc_metrics['tire_to_suspension_work_ratio_' + corner] = {}
                            for s in self.segments:
                                self.lmc_metrics['tire_to_suspension_work_ratio_' + corner][s.label] = []
                                idx = -1
                                for m in self.lmc_metrics['tire_vertical_work_' + corner][s.label]:
                                    idx += 1
                                    self.lmc_metrics['tire_to_suspension_work_ratio_' + corner][s.label].append = m \
                                    / self.lmc_metrics['suspension_work_' + corner][s.label][idx]
                        
    def compute_grip_metrics(self):
        # Define high pass filter above 2 Hz to filter tire vertical loads
        # Filter parameters
        cutoff_freq = 2  # Hz
        order = 4  # Filter order (higher = steeper rolloff)

        # Design the filter
        if 'tire_vertical_force_lf' in self.data and 'tire_vertical_force_rf' in self.data \
            and 'tire_vertical_force_lr' in self.data and 'tire_vertical_force_rr' in self.data:

            # Initialize a dict for the numpy arrays of tire vertical force
            tire_vertical_force = {}

            # Method 1: Using butter() - returns filter coefficients
            b, a = signal.butter(order, cutoff_freq, btype='high', fs=self.data['tire_vertical_force_lf']['rate'])
            rate_string = str(self.data['tire_vertical_force_lf']['rate'])

            for corner in corners:
                self.lmc_metrics['normalized_grip_' + corner] = {}
                tire_vertical_force[corner] = numpy.array(self.data['tire_vertical_force_' + corner]['data'])
                tire_vertical_force_hpf = signal.filtfilt(b, a, tire_vertical_force[corner])

                for s in self.segment_indices[rate_string]:
                    self.lmc_metrics['normalized_grip_' + corner][s] = []
                    for i in self.segment_indices[rate_string][s]:         
                        average_fz = numpy.mean(-tire_vertical_force[corner][i])
                        basic_grip = numpy.std(tire_vertical_force_hpf[i])
                        self.lmc_metrics['normalized_grip_' + corner][s].append(100 * basic_grip / average_fz) # Calculate as a percentage of average load

            # Now do axle grips
            front_axle_vertical_force = tire_vertical_force['lf'] + tire_vertical_force['rf']
            front_axle_vertical_force_hpf = signal.filtfilt(b, a, front_axle_vertical_force)

            rear_axle_vertical_force = tire_vertical_force['lr'] + tire_vertical_force['rr']
            rear_axle_vertical_force_hpf = signal.filtfilt(b, a, rear_axle_vertical_force)

            total_vertical_force = front_axle_vertical_force + rear_axle_vertical_force
            total_vertical_force_hpf = signal.filtfilt(b, a, total_vertical_force)

            self.lmc_metrics['normalized_grip_front_axle'] = {}
            self.lmc_metrics['normalized_grip_rear_axle'] = {}
            self.lmc_metrics['normalized_grip_total'] = {}

            for s in self.segment_indices[rate_string]:
                self.lmc_metrics['normalized_grip_front_axle'][s] = []
                self.lmc_metrics['normalized_grip_rear_axle'][s] = []
                self.lmc_metrics['normalized_grip_total'][s] = []

                for i in self.segment_indices[rate_string][s]:
                    front_axle_average_fz = numpy.mean(-front_axle_vertical_force[i]) # Sign flip because sim convention is negative Fz
                    front_axle_grip = numpy.std(front_axle_vertical_force_hpf[i])
                    self.lmc_metrics['normalized_grip_front_axle'][s].append(100 * front_axle_grip / front_axle_average_fz) # Calculate as a percentage of average load
            
                    rear_axle_average_fz = numpy.mean(-rear_axle_vertical_force[i]) # Sign flip because sim convention is negative Fz
                    rear_axle_grip = numpy.std(rear_axle_vertical_force_hpf[i])
                    self.lmc_metrics['normalized_grip_rear_axle'][s].append(100 * rear_axle_grip / rear_axle_average_fz) # Calculate as a percentage of average load

                    total_average_fz = numpy.mean(-total_vertical_force[i]) # Sign flip because sim convention is negative Fz
                    total_grip = numpy.std(total_vertical_force_hpf[i])
                    self.lmc_metrics['normalized_grip_total'][s].append(100 * total_grip / total_average_fz) # Calculate as a percentage of average load

    def compute_impulse_metrics(self):
        if 'time' in self.data:
            # Chassis rub block and bumpstop impulse
            for corner in corners:
                if 'chassis_rub_block_contact_force_' + corner in self.data:
                    chassis_rub_block_contact_force, time_vector = self.create_array_and_time_vector(self.data['chassis_rub_block_contact_force_' + corner])
                    self.lmc_metrics['chassis_rub_block_impulse_' + corner] = self.compute_integral_for_segments(chassis_rub_block_contact_force, time_vector, 
                                                                                                                 self.data['chassis_rub_block_contact_force_' + corner]['rate'])
                if 'bumpstop_force_' + corner in self.data:
                    bumpstop_force, time_vector = self.create_array_and_time_vector(self.data['bumpstop_force_' + corner])                    
                    self.lmc_metrics['bumpstop_impulse_' + corner] = self.compute_integral_for_segments(bumpstop_force, time_vector, 
                                                                                                        self.data['bumpstop_force_' + corner]['rate'])

            # Front clip rub block impulse
            if 'front_clip_rub_block_contact_force_left' in self.data:
                front_clip_rub_block_contact_force_left, time_vector = self.create_array_and_time_vector(self.data['front_clip_rub_block_contact_force_left'])                    
                self.lmc_metrics['front_clip_rub_block_impulse_left'] = self.compute_integral_for_segments(front_clip_rub_block_contact_force_left, time_vector,
                                                                                                           self.data['front_clip_rub_block_contact_force_left']['rate'])           

            if 'front_clip_rub_block_contact_force_right' in self.data:
                front_clip_rub_block_contact_force_right, time_vector = self.create_array_and_time_vector(self.data['front_clip_rub_block_contact_force_right'])                    
                self.lmc_metrics['front_clip_rub_block_impulse_right'] = self.compute_integral_for_segments(front_clip_rub_block_contact_force_right, time_vector,
                                                                                                            self.data['front_clip_rub_block_contact_force_right']['rate'])

            # Splitter impulse
            if 'splitter_force_left' in self.data:
                splitter_force_left, time_vector = self.create_array_and_time_vector(self.data['splitter_force_left'])                    
                self.lmc_metrics['splitter_impulse_left'] = self.compute_integral_for_segments(splitter_force_left, time_vector, self.data['splitter_force_left']['rate'])
            if 'splitter_force_right' in self.data:
                splitter_force_right, time_vector = self.create_array_and_time_vector(self.data['splitter_force_right'])                    
                self.lmc_metrics['splitter_impulse_right'] = self.compute_integral_for_segments(splitter_force_right, time_vector, self.data['splitter_force_right']['rate'])
            if 'splitter_force_outer_left' in self.data:
                splitter_force_outer_left, time_vector = self.create_array_and_time_vector(self.data['splitter_force_outer_left'])                    
                self.lmc_metrics['splitter_impulse_outer_left'] = self.compute_integral_for_segments(splitter_force_outer_left, time_vector, self.data['splitter_force_outer_left']['rate'])
            if 'splitter_force_outer_right' in self.data:
                splitter_force_outer_right, time_vector = self.create_array_and_time_vector(self.data['splitter_force_outer_right'])                    
                self.lmc_metrics['splitter_impulse_outer_right'] = self.compute_integral_for_segments(splitter_force_outer_right, time_vector, self.data['splitter_force_outer_right']['rate'])

    def compute_psd_statistics(self, channel):
        # Samples per PSD segment. Want ~5 seconds of data per segment with will give freqency resolution of 0.2 Hz.
        # This is at the higher end of recommended values. Higher numbers of samples gives better low frequency resolution. Lower
        # numbers of samples provide better noise averaging for higher frequency analysis.
        # Want this to be a power of two (or products of small primes) for computational efficiency. So 512 for 100 Hz sample rate, 1024 for 200 Hz.
        # scipy fft next_fast_len returns the next value that's a product of small primes (2, 3, 5, 7)...actually yields 500 for 100 Hz rate
        nperseg = fft.next_fast_len(5 * channel['rate'].astype(numpy.int32))

        # Rule of thumb is that there should be 5-10 segments minimum for good statistics from a measurement.
        # Claude has code to determine this, but using a recommended 50% overlap to compute the Welch spectrum means we're automatically 
        # creating more segments. A ~20 second short track lap would be 4 segments without overlap, but 50% overlap makes it 7 segments

        # Check to see if lap_count is in data. If so, pull out the data from the timed lap
        is_timed_lap = numpy.ones(numpy.shape(numpy.array(self.data['time'])[:, 0]), dtype=numpy.bool)
        if 'lap_count' in self.data:
            is_timed_lap = numpy.array(self.data['lap_count'])[:, 0] == self.timed_lap
        timed_lap_data = channel[is_timed_lap]

        # Setting nfft to 2x points per segment to introduce zero padding for spectral smoothness. Power is conserved regardless of nfft.

        # Hann window is used to balance leakage control vs. frequency resolution. Standard choice for vehicle applications (ISO 2631 standard)

        # Density scaling to preserve units (pitch velocity PSD would be (deg/s)^2/Hz). Normalizes the power by frequency bin width, and allows integration to get total power.

        f, psd = signal.welch(
                timed_lap_data,
                fs=self.sample_rate,
                window='hann',
                nperseg=nperseg,
                noverlap=nperseg/2,  # 50% overlap
                scaling='density',
                nfft=2*nperseg
            )
        
        peak_index = numpy.argmax(psd)
        peak_power_frequency = f[peak_index]
        peak_power = psd[peak_index]
        total_power = numpy.trapezoid(psd, f)

        # We could also do some power calculation across frequency bands. Square root of power yields RMS average velocity over that band.

        return peak_power, peak_power_frequency, total_power

    def compute_psd_metrics(self):
        # Set up filter to high pass chassis IMU signals. Take the shape of the racetrack out of the velocities.
        # Not a huge difference on chassis heave velocity, but significant for roll/pitch
        # Define high pass filter above 2 Hz to filter tire vertical loads
        # Filter parameters
        cutoff_freq = 2  # Hz
        order = 4  # Filter order (higher = steeper rolloff)

        # Design the filter
        if not self.sample_rate is None:
            # Method 1: Using butter() - returns filter coefficients
            b, a = signal.butter(order, cutoff_freq, btype='high', fs=self.sample_rate)


            # Body heave PSD
            if 'chassis_vertical_vel_gnd' in self.data:
                # Convert heave units to in/s to get PSD magnitude more in line with roll and pitch.
                chassis_vertical_vel_gnd_hpf = 12 * signal.filtfilt(b, a, numpy.array(self.data['chassis_vertical_vel_gnd'])[:, 0])
                peak_power, peak_power_frequency, total_power = self.compute_psd_statistics(chassis_vertical_vel_gnd_hpf)
                self.lmc_metrics['chassis_vertical_vel_gnd_psd_stats'] = {
                    "peak_power": peak_power,
                    "peak_power_frequency": peak_power_frequency,
                    "total_power": total_power
                }

                # Add lmc metric for trd aggregation pass through
                self.data['chassis_vertical_vel_gnd_psd_stats_peak_power'] = (peak_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_vertical_vel_gnd_psd_stats_peak_power'] = ''
                self.data['chassis_vertical_vel_gnd_psd_stats_peak_power_frequency'] = (peak_power_frequency * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_vertical_vel_gnd_psd_stats_peak_power_frequency'] = 'Hz'
                self.data['chassis_vertical_vel_gnd_psd_stats_total_power'] = (total_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_vertical_vel_gnd_psd_stats_total_power'] = ''

            # Body pitch PSD
            if 'chassis_pitch_angvel_imu' in self.data:
                chassis_pitch_angvel_imu_hpf = signal.filtfilt(b, a, numpy.array(self.data['chassis_pitch_angvel_imu'])[:, 0])               
                peak_power, peak_power_frequency, total_power = self.compute_psd_statistics(chassis_pitch_angvel_imu_hpf)
                self.lmc_metrics['chassis_pitch_angvel_imu_psd_stats'] = {
                    "peak_power": peak_power,
                    "peak_power_frequency": peak_power_frequency,
                    "total_power": total_power
                }

                # Add lmc metric for trd aggregation pass through
                self.data['chassis_pitch_angvel_imu_psd_stats_peak_power'] = (peak_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_pitch_angvel_imu_psd_stats_peak_power'] = ''
                self.data['chassis_pitch_angvel_imu_psd_stats_peak_power_frequency'] = (peak_power_frequency * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_pitch_angvel_imu_psd_stats_peak_power_frequency'] = 'Hz'
                self.data['chassis_pitch_angvel_imu_psd_stats_total_power'] = (total_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_pitch_angvel_imu_psd_stats_total_power'] = ''

            # Body roll PSD
            if 'chassis_roll_angvel_imu' in self.data:
                chassis_roll_angvel_imu_hpf = signal.filtfilt(b, a, numpy.array(self.data['chassis_roll_angvel_imu'])[:, 0])               
                peak_power, peak_power_frequency, total_power = self.compute_psd_statistics(chassis_roll_angvel_imu_hpf)
                self.lmc_metrics['chassis_roll_angvel_imu_psd_stats'] = {
                    "peak_power": peak_power,
                    "peak_power_frequency": peak_power_frequency,
                    "total_power": total_power
                }

                # Add lmc metric for trd aggregation pass through
                self.data['chassis_roll_angvel_imu_psd_stats_peak_power'] = (peak_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_roll_angvel_imu_psd_stats_peak_power'] = ''
                self.data['chassis_roll_angvel_imu_psd_stats_peak_power_frequency'] = (peak_power_frequency * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_roll_angvel_imu_psd_stats_peak_power_frequency'] = 'Hz'
                self.data['chassis_roll_angvel_imu_psd_stats_total_power'] = (total_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['chassis_roll_angvel_imu_psd_stats_total_power'] = ''

            # Splitter height PSD
            # Do a high pass filter on the splitter/rear aero heights to be consistent with 8-post processing. 
            # 8-post data shows peak power at 0.2 Hz if no filtering is performed.
            b_1hz, a_1hz = signal.butter(order, 1, btype='high', fs=self.sample_rate)
            if 'aero_splitter_height' in self.data:
                aero_splitter_height_hpf = signal.filtfilt(b_1hz, a_1hz, numpy.array(self.data['aero_splitter_height'])[:, 0]) 
                peak_power, peak_power_frequency, total_power = self.compute_psd_statistics(aero_splitter_height_hpf)
                self.lmc_metrics['aero_splitter_height_psd_stats'] = {
                    "peak_power": peak_power,
                    "peak_power_frequency": peak_power_frequency,
                    "total_power": total_power
                }

                self.data['aero_splitter_height_psd_stats_peak_power'] = (peak_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['aero_splitter_height_psd_stats_peak_power'] = ''
                self.data['aero_splitter_height_psd_stats_peak_power_frequency'] = (peak_power_frequency * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['aero_splitter_height_psd_stats_peak_power_frequency'] = 'Hz'
                self.data['aero_splitter_height_psd_stats_total_power'] = (total_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['aero_splitter_height_psd_stats_total_power'] = ''

            # Rear aero height PSD
            if 'aero_rideheight_rear' in self.data:
                aero_rideheight_rear_hpf = signal.filtfilt(b_1hz, a_1hz, numpy.array(self.data['aero_rideheight_rear'])[:, 0])               
                peak_power, peak_power_frequency, total_power = self.compute_psd_statistics(aero_rideheight_rear_hpf)
                self.lmc_metrics['aero_rideheight_rear_psd_stats'] = {
                    "peak_power": peak_power,
                    "peak_power_frequency": peak_power_frequency,
                    "total_power": total_power
                }

                self.data['aero_rideheight_rear_psd_stats_peak_power'] = (peak_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['aero_rideheight_rear_psd_stats_peak_power'] = ''
                self.data['aero_rideheight_rear_psd_stats_peak_power_frequency'] = (peak_power_frequency * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['aero_rideheight_rear_psd_stats_peak_power_frequency'] = 'Hz'
                self.data['aero_rideheight_rear_psd_stats_total_power'] = (total_power * numpy.ones(self.data_length)).reshape(-1, 1).tolist() # create empty list of proper length of data for lmc trd passthrough
                self.units['aero_rideheight_rear_psd_stats_total_power'] = ''
