import numpy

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
        self.sample_rate = None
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
