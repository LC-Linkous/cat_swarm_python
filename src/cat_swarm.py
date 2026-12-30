#! /usr/bin/python3

##--------------------------------------------------------------------\
#   cat_swarm_quantum
#   './cat_swarm_quantum/src/cat_swarm.py'
#   A quantum-inspired Cat swarm optimization class. This class follows the same 
#       format as pso_python and pso_basic to make them interchangeable
#       in function calls. 
#       
#
#   Author(s): Lauren Linkous
#   Last update: June 6, 2026
##--------------------------------------------------------------------\


import numpy as np
from numpy.random import Generator, MT19937, shuffle
import sys
# overflow, divide-by-zero and invalid values are raised so that they can be caught.
# underflow only rounds a tiny number to 0, so it is not treated as an error
np.seterr(all='raise', under='ignore')


class swarm:
    # arguments should take the form: 
    # swarm([[float, float, ...]], [[float, float, ...]], [[float, ...]], float, int,
    # func, func,
    # dataFrame,
    # class obj, 
    # bool, [int, int, ...], 
    # int)  
    #  
    # opt_df contains class-specific tuning parameters
    # NO_OF_PARTICLES: int
    # weights: [[float, float, float]]
    # boundary: int. 1 = random, 2 = reflecting, 3 = absorbing,   4 = invisible
    # MR: float. Small value
    # SMP: int
    # SRD: float
    # CDC: int
    # SPC: bool
    # beta: float            

    def __init__(self,  lbound, ubound, targets, E_TOL, maxit,
                obj_func, constr_func, 
                opt_df,
                parent=None, 
                evaluate_threshold=False, obj_threshold=None,
                decimal_limit = 4): 
        

        # Optional parent class func call to write out values that trigger constraint issues
        self.parent = parent 

        self.number_decimals = int(decimal_limit)  # limit the number of decimals
                                              # used in cases where real life has limitations on resolution



        #evaluation method for targets
        # True: Evaluate as true targets
        # False: Evaluate as thesholds based on information in obj_threshold
        if evaluate_threshold==False:
            self.evaluate_threshold = False
            self.obj_threshold = None

        else:
            if not(len(obj_threshold) == len(targets)):
                self.debug_message_printout("WARNING: THRESHOLD option selected.  +\
                Dimensions for THRESHOLD do not match TARGET array. Defaulting to TARGET search.")
                self.evaluate_threshold = False
                self.obj_threshold = None
            else:
                self.evaluate_threshold = evaluate_threshold #bool
                self.obj_threshold = np.array(obj_threshold).reshape(-1, 1) #np.array
        


        #unpack the opt_df standardized vals
        NO_OF_PARTICLES = int(opt_df['NO_OF_PARTICLES'][0])
        weights = np.array(opt_df['WEIGHTS'][0])
        boundary = int(opt_df['BOUNDARY'][0])
        MR = float(opt_df['MR'][0])
        SMP = int(opt_df['SMP'][0])
        SRD = float(opt_df['SRD'][0])
        CDC = int(opt_df['CDC'][0])
        SPC = bool(opt_df['SPC'][0])
        beta = float(opt_df['BETA'][0])



        heightl = np.shape(lbound)[0]
        widthl = np.shape(lbound)[1]
        heightu = np.shape(ubound)[0]
        widthu = np.shape(ubound)[1]

        lbound = np.array(lbound[0])
        ubound = np.array(ubound[0])

        self.rng = Generator(MT19937())

        if ((heightl > 1) and (widthl > 1)) \
           or ((heightu > 1) and (widthu > 1)) \
           or (heightu != heightl) \
           or (widthl != widthu):
            
            if self.parent == None:
                pass
            else:
                self.parent.record_params()
                self.debug_message_printout("Error lbound and ubound must be 1xN-dimensional \
                                                        arrays  with the same length")
           
        else:
        
            if heightl == 1:
                lbound = lbound
        
            if heightu == 1:
                ubound = ubound

            self.lbound = lbound
            self.ubound = ubound
            variation = ubound-lbound


            #randomly initialize the positions and velocities of the cats
            # position
            self.M = np.round(np.array(np.multiply(self.rng.random((1,np.max([heightl, widthl]))), variation)+lbound), self.number_decimals)
           

  
            for i in range(2,int(NO_OF_PARTICLES)+1):
                
                M = np.round(np.array(np.multiply(self.rng.random((1,np.max([heightl, widthl]))), variation)+lbound), self.number_decimals)

                self.M = \
                    np.vstack([self.M, 
                               M])

            #randomly classify cats into seeking or tracing. 
                # 0 = tracing, 1 = seeking
            # MR controls how many cats are tracking (usually a small amount),
                # however it is random WHICH cats are tracking

            # cat vars
            self.MR = MR  #mixture ratio (MR), % of population in tracing state
            self.SMP = SMP
            self.SRD = SRD
            self.CDC = CDC
            self.SPC = SPC
 
            
            cat_mode = np.array([[1]]) # if there's 1 cat, just make it seeking to start
            
            if NO_OF_PARTICLES >1: #more cats
                tracingRatio = int(self.MR*NO_OF_PARTICLES) #how many tracing in population
                # arrays of tracing (0) or seeking (1)
                array_of_zeros = np.zeros((tracingRatio,1))
                array_of_ones = np.ones((NO_OF_PARTICLES-tracingRatio,1))   

                # combine arrays for whole population
                cat_mode = np.concatenate((cat_mode, array_of_zeros, array_of_ones))

                # shuffle
                self.rng.shuffle(cat_mode)

            self.cat_mode = cat_mode



            '''
            self.M                      : An array of current particle (cat) locations.
            self.cat_mode               : An array of if cats are in tracing (0) or seeking (1) mode
            self.MR                     : Mixture ratio (MR). Small value for tracing population
            self.SMP                    : seeking memory pool. Num copies of cats made 
            self.SRD                    : seeking range of the selected dimension 
            self.CDC                    : counts of dimension to change. mutation.
            self.SPC                    : self-position consideration. boolean.
            self.beta                   : Float constant controlling influence between the personal and global best positions
            self.output_size            : An integer value for the output size of obj func (y-vals)
            self.input_size             : An integer value for the input size of the obj func (x-vals)
            self.Active                 : An array indicating the activity status of each particle. (e.g., in bounds)
            self.Gb                     : Global best position, initialized with a large value.
            self.F_Gb                   : Fitness value corresponding to the global best position.
            self.Pb                     : Personal best position for each particle.
            self.F_Pb                   : Fitness value corresponding to the personal best position for each particle.
            self.weights                : Weights for the optimization process.
            self.targets                : Target values for the optimization process.
            self.maxit                  : Maximum number of iterations.
            self.E_TOL                  : Error tolerance.
            self.obj_func               : Objective function to be optimized.      
            self.constr_func            : Constraint function.  
            self.iter                   : Current iteration count.
            self.current_particle       : Index of the current particle being evaluated.
            self.number_of_particles    : Total number of particles. 
            self.allow_update           : Flag indicating whether to allow updates.
            self.boundary               : Boundary conditions for the optimization problem.
            self.Flist                  : List to store fitness values.
            self.Fvals                  : List to store fitness values.
            self.Mlast                  : Last location of particle
            '''
            self.beta = beta
            self.output_size = len(targets)
            self.input_size = len(lbound)
            self.Active = np.ones((NO_OF_PARTICLES))                        
            self.Gb = sys.maxsize*np.ones((1,np.max([heightl, widthl])))   
            self.F_Gb = sys.maxsize*np.ones((1,self.output_size))                
            self.Pb = sys.maxsize*np.ones(np.shape(self.M))                 
            self.F_Pb = sys.maxsize*np.ones((NO_OF_PARTICLES,self.output_size))  
            self.weights = np.array(weights[0])
            if np.size(self.weights) not in (1, len(lbound)):
                msg = "ERROR: WEIGHTS needs one value per input variable. Got " + \
                    str(np.size(self.weights)) + " for " + str(len(lbound)) + " inputs."
                self.debug_message_printout(msg)
                raise ValueError(msg)
            self.targets = np.array(targets).reshape(-1, 1)                  
            self.maxit = maxit                                             
            self.E_TOL = E_TOL                                              
            self.obj_func = obj_func                                             
            self.constr_func = constr_func                                   
            self.iter = 0                                                   
            self.current_particle = 0                                       
            self.number_of_particles = NO_OF_PARTICLES                      
            self.allow_update = 0                                           
            self.boundary = boundary                                       
            self.Flist = []                                                 
            self.Fvals = []                                                 
            # limit for the random search for a feasible location
            self.max_respawn_tries = 10000
            # the starting locations have to meet the constraints too
            for i in range(0, NO_OF_PARTICLES):
                self.random_bound(i)
            self.Mlast = 1*self.M[0]
                                        

            self.createCandidateSet = True
            self.candidateCtr = 0             
            self.candidate_positions = []
            self.candidate_probability = []      
            self.fitness_values = []
            self.doneCandidateIteration = True     
            self.evaluateCandidate = False 


            self.debug_message_printout("swarm successfully initialized")
            

    
    def call_objective(self, allow_update):
        if self.Active[self.current_particle]:

            if self.evaluateCandidate == False:
                # Normal objective function call for particle
                # call the objective function. 
                # If there's an issue with the function execution, 'noError' returns False
                newFVals, noError = self.obj_func(self.M[self.current_particle], self.output_size)
                if noError == True:
                    self.Fvals = np.array(newFVals).reshape(-1, 1)
                    if allow_update:
                        # EVALUATE OBJECTIVE FUNCTION - TARGET OR THRESHOLD
                        self.Flist = self.objective_function_evaluation(self.Fvals, self.targets)# abs(self.targets - self.Fvals)
                        self.iter = self.iter + 1
                        self.allow_update = 1
                        # record the result now, so that the last evaluation is never lost
                        self.check_global_local(self.Flist, self.current_particle)
                    else:
                        self.allow_update = 0
                else:
                    self.failed_evaluation(allow_update)
            else:
                # evaluating a candidate position
                # call the objective function. 
                # If there's an issue with the function execution, 'noError' returns False

                # Seeking
                # Step 3: calculate fitness values of all candidates
                # with additional error checking  

                newFVals, noError = self.obj_func(self.candidate_positions[self.candidateCtr], self.output_size)
                if allow_update:
                    # every objective function call is counted, including candidates
                    self.iter = self.iter + 1
                    self.allow_update = 1
                    if noError == True:
                        # candidates are ranked by distance from the target (or threshold),
                        # the same as every other location
                        candidateFlist = self.objective_function_evaluation(np.array(newFVals).reshape(-1, 1), self.targets)
                        self.fitness_values[self.candidateCtr] = np.hstack(candidateFlist)
                        # it has been simulated, so it can be the best location found
                        self.check_global_local(candidateFlist, self.current_particle,
                                                self.candidate_positions[self.candidateCtr])
                    else:
                        pass # leave as sys.maxsize
                else:
                    # paused. the same candidate is evaluated again on the next call
                    self.allow_update = 0


            return noError# return is for error reporting purposes only


    def failed_evaluation(self, allow_update):
        # The objective function (e.g., a simulation) reported an error, so there is no
        # fitness for this location.
        # * step() must not run on the values left over from the previous evaluation
        # * the attempt counts as an iteration, because the simulation was called. This
        #   also means that a run where everything fails still ends at maxit
        # * the particle is moved to a new location, which the next call evaluates
        # If allow_update is False nothing changes, so the controller can retry the
        # same location.
        self.allow_update = 0
        if allow_update:
            self.iter = self.iter + 1
            point = self.random_feasible_point()
            if point is not None:
                self.M[self.current_particle] = point

    def objective_function_evaluation(self, Fvals, targets):
        #pass in the Fvals & targets so that it's easier to track bugs

        # this uses the fitness values and target (or threshold) to determine the Flist values
        # Option #1: TARGET
        # get DISTANCE FROM TARGET
        # Option #2: THRESHOLD
        # use THRESHOLD TO DETERMINE INTEREST
        # if threshold is met, the distance is set to a small value (epsilon).
        #  Setting the 'distance' to epsilon, the convergence value check can
        # also remain the same format. 


        # testing different values of epsilon
        epsilon = np.finfo(float).eps #smallest system constant
        # Ex: 2.220446049250313e-16  
        # #may be greater than tolerance if tolerance is set very low for testing
        #epsilon = 10**-18
        #epsilon = 0  # causes issues with imag. numbers

        Flist = np.zeros(len(Fvals))


        if self.evaluate_threshold == True: #THRESHOLD
            ctr = 0
            for i in targets:
                o_thres = int(self.obj_threshold[ctr].item()) #force type as err check (NumPy 2 safe)
                t = targets[ctr].item()
                fv = Fvals[ctr].item()

                if o_thres == 0: #TARGET. default
                    # sets Flist[ctr] as abs distance of  Fvals[ctr] from target
                    Flist[ctr] = abs(t - fv)

                elif o_thres == 1: #LESS THAN OR EQUAL 
                    # checks if the Fvals[ctr] is LESS THAN OR EQUAL to target
                    # if yes, then distance is 0 (considered 'on target)
                    # if no, then Flist is abs distance of  Fvals[ctr] from target
                    if fv <= t:
                        Flist[ctr] = epsilon
                    else:
                        Flist[ctr] = abs(t - fv)

                elif o_thres == 2: #GREATER THAN OR EQUAL
                    # checks if the Fvals[ctr] is GREATER THAN OR EQUAL to target
                    # if yes, then distance is 0 (considered 'on target)
                    # if no, then Flist is abs distance of  Fvals[ctr] from target
                    if fv >= t:
                        Flist[ctr] = epsilon
                    else:
                        Flist[ctr] = abs(t - fv)

                else: #o_thres == 0. #TARGET. default
                    self.debug_message_printout("ERROR: unrecognized threshold value. Evaluating as TARGET")
                    Flist[ctr] = abs(t - fv)

                ctr = ctr + 1

        else: #TARGET as default
            # arrays are already the same dimensions. 
            # no need to loop and compare to anything
            Flist = abs(targets - Fvals)

        return Flist




    def feasible_candidate(self, point):
        # Candidate positions are simulated too, so they have to stay inside the bounds
        # and meet the constraints. Used for every boundary type: a candidate is a copy
        # the cat is considering, so it cannot leave the search space.
        point = np.clip(np.round(point, self.number_decimals), self.lbound, self.ubound)
        if not self.constr_func(point):
            new_point = self.random_feasible_point()
            if new_point is not None:
                point = new_point
        return point

    def seeking_mode_create_candidates(self, particle):
        # this is the "resting" function for the cat swarm
        # SMP : seeking memory pool. Num copies of cats made 
        # SRD : seeking range of the selected dimension 
        # CDC : counts of dimension to change. mutation.
        # SPC : self-position consideration. boolean.
        

        # Step 1: generate candidate positions (copies)
        current_position = self.M[particle]
               
        if self.SPC == True: # current cat included in pool (added later)
            self.candidate_positions = np.tile(current_position, (self.SMP-1, 1))
        else: # current cat not included. make SMP copies
            self.candidate_positions  = np.tile(current_position, (self.SMP, 1))

        # Step 2: modify each candidate position
            # new_position = (1+(random sign)*SRD)*current_position
        # duplicate locals to stick with eqs. in README
        p = self.Pb[particle]                # personal best
        g = np.hstack(self.Gb)               # global best

        # Mean Best Position (for the cat)
        mb = self.beta* p + (1 - self.beta) * g

        for i in range(len(self.candidate_positions)):
            # Position Update (Update Rule), applied on copies
            u = self.rng.uniform(size=(1,self.input_size))
            sign = self.rng.choice([-1, 1], size=(1,self.input_size)) # the +/- in the update rule
            # u is in [0,1), and 1-u is in (0,1], so the log is always finite
            self.candidate_positions[i] = mb + sign * self.beta * np.abs(p - g) * np.log(1 / (1 - u))

        for i in range(len(self.candidate_positions)):
            self.candidate_positions[i] = self.feasible_candidate(self.candidate_positions[i])

        if self.SPC== True: # add current cat into the pool
            self.candidate_positions = np.vstack((self.candidate_positions, current_position))

        # Step 3: calculate fitness values of all candidates
            # with additional error checking
        self.fitness_values =  np.ones((self.SMP,self.output_size))*sys.maxsize

        # Step 3: calculate fitness values of all candidates
        # with additional error checking  
        # 
        # HAPPENS IN OBJECTIVE FUNCTION CALL     


    def seeking_mode_best_position(self, particle):
        # Step 4: Select the best position based on fitness
            #If all Fitness_values are not exactly equal, calculate the selecting probability of each
            #candidate point by equation (1), otherwise set all the selecting probability
            #of each candidate point be 1. (2007, computational intelligence based on the behaviour of cats)

        # Compute the L2 norm of each row
        l2_norms = np.linalg.norm(self.fitness_values, axis=1)

        # candidates that could not be evaluated are still at the sys.maxsize placeholder.
        # They cannot be selected, and must not stretch the range used for the others.
        usable = l2_norms < sys.maxsize
        if not np.any(usable):
            return # nothing could be evaluated. the cat stays where it is

        FSmin = np.min(l2_norms[usable])
        FSmax = np.max(l2_norms[usable]) # max bc minimization problem
        self.candidate_probability = usable.astype(float)
        if FSmax != FSmin:
            # prob = abs(fitness_cat-fitness_max)/(fitness_max - fitness_min)
            self.candidate_probability[usable] = np.abs(l2_norms[usable]-FSmax)/(FSmax-FSmin)

        # normalize the probability so it adds to 1
        self.candidate_probability = self.candidate_probability/np.sum(self.candidate_probability)
        # Randomly select new position
        candidate_idx = np.arange(0, len(self.candidate_probability), 1)

        new_position = self.rng.choice(candidate_idx, 1, p=self.candidate_probability)

        self.M[particle] = np.round(self.candidate_positions[new_position], self.number_decimals)
            


    def tracing_mode(self, particle):
        # this is the "movement" function for the cat swarm
        p = self.Pb[particle]             # personal best
        g = self.Gb                       # global best
        u = self.rng.uniform(size=self.input_size)
        # new location
        self.M[particle] = np.round(p  + self.weights * u * (g - p), self.number_decimals)

      
    def check_bounds(self, particle):
        update = 0
        for i in range(0,(np.shape(self.M)[1])):
            if (self.lbound[i] > self.M[particle,i]) \
               or (self.ubound[i] < self.M[particle,i]):
                update = i+1        
        return update


    def random_feasible_point(self):
        # Draw a new location that is inside the bounds AND meets the constraints.
        # Every dimension gets its own random number. (One number shared by all
        # dimensions only reaches points on the line from lbound to ubound, so a
        # feasible region away from that line could never be found.)
        # Returns None if nothing feasible is found in max_respawn_tries draws.
        variation = self.ubound - self.lbound
        for i in range(0, self.max_respawn_tries):
            point = np.round(self.rng.random(len(self.lbound))*variation + self.lbound, self.number_decimals)
            # rounding can step just outside of a narrow range
            point = np.clip(point, self.lbound, self.ubound)
            if self.constr_func(point):
                return point
        return None

    def random_bound(self, particle):
        # If particle is out of bounds, or does not meet the constraints, respawn it
        # at a random location that does.
        if (self.check_bounds(particle) > 0) or not self.constr_func(self.M[particle]):
            point = self.random_feasible_point()
            if point is None:
                # fall back to the best location this particle has already evaluated
                if np.linalg.norm(self.F_Pb[particle]) < sys.maxsize:
                    point = 1*self.Pb[particle]
                else:
                    msg = "ERROR: no location that meets the constraints was found in " + \
                        str(self.max_respawn_tries) + " random tries. Check constr_func and the bounds."
                    self.debug_message_printout(msg)
                    raise RuntimeError(msg)
            self.M[particle] = point

    def reflecting_bound(self, particle):
        # The particle bounces off of the bound: the overshoot is folded back into the
        # search space. There is no velocity in this optimizer to reverse.
        if self.check_bounds(particle) > 0:
            # fold the overshoot back from the wall it crossed, in every dimension
            width = self.ubound - self.lbound
            width = np.where(width == 0, 1.0, width)
            offset = np.mod(self.M[particle] - self.lbound, 2*width)
            self.M[particle] = np.round(self.lbound + np.where(offset > width, 2*width - offset, offset), self.number_decimals)
            self.M[particle] = np.clip(self.M[particle], self.lbound, self.ubound)
        # respawn if the constraints are not met
        self.random_bound(particle)

    def absorbing_bound(self, particle):
        # The particle stops where its path from the last location (Mlast) meets the
        # bound. There is no velocity in this optimizer to absorb.
        if self.check_bounds(particle) > 0:
            move = self.M[particle] - self.Mlast
            fraction = 1.0
            for i in range(0, len(move)):
                if self.M[particle,i] > self.ubound[i]:
                    fraction = min(fraction, (self.ubound[i] - self.Mlast[i])/move[i])
                elif self.M[particle,i] < self.lbound[i]:
                    fraction = min(fraction, (self.lbound[i] - self.Mlast[i])/move[i])
            self.M[particle] = np.round(self.Mlast + fraction*move, self.number_decimals)
            self.M[particle] = np.clip(self.M[particle], self.lbound, self.ubound)
        # respawn if the constraints are not met
        self.random_bound(particle)

    def invisible_bound(self, particle):
        if (self.check_bounds(particle) > 0) or not self.constr_func(self.M[particle]):
            self.Active[particle] = 0
            if self.all_inactive():
                self.debug_message_printout("WARNING: every particle has left the search space (INVISIBLE boundary). Ending the optimization early.")

    def handle_bounds(self, particle):
        if self.boundary == 1:
            self.random_bound(particle)
        elif self.boundary == 2:
            self.reflecting_bound(particle)
        elif self.boundary == 3:
            self.absorbing_bound(particle)
        elif self.boundary == 4:
            self.invisible_bound(particle)
        else:
            self.debug_message_printout("Error: No boundary is set!")

    def check_global_local(self, Flist, particle, position=None):
        # position is only needed when it is not the current location of the particle
        # (i.e., when a candidate was evaluated)
        if position is None:
            position = self.M[particle]

        if np.linalg.norm(Flist) < np.linalg.norm(self.F_Gb):
            self.F_Gb = np.array([Flist])
            self.Gb = np.array(position)
        
        if np.linalg.norm(Flist) < np.linalg.norm(self.F_Pb[particle]):
            self.F_Pb[particle] = np.squeeze(Flist)
            self.Pb[particle] = position

    def converged(self):
        convergence = np.linalg.norm(self.F_Gb) < self.E_TOL
        return convergence
    
    def maxed(self):
        max_iter = self.iter >= self.maxit
        return max_iter
    
    def all_inactive(self):
        # With the INVISIBLE boundary (4), particles that leave are not evaluated again.
        # Once all of them have left, iter cannot advance, so the run has to end.
        return not np.any(self.Active)

    def complete(self):
        done = self.converged() or self.maxed() or self.all_inactive()
        return done

    def step(self, suppress_output):
        if not suppress_output:
            msg = "\n-----------------------------\n" + \
                "STEP #" + str(self.iter) +"\n" + \
                "-----------------------------\n" + \
                "Current Particle:\n" + \
                str(self.current_particle) +"\n" + \
                "Current Particle Location\n" + \
                str(self.M[self.current_particle]) +"\n" + \
                "Current Seeking/Tracing Status\n" + \
                str(self.cat_mode[self.current_particle]) +"\n" + \
                "Absolute mean deviation\n" + \
                str(self.absolute_mean_deviation_of_particles()) +"\n" + \
                "-----------------------------"
            self.debug_message_printout(msg)
            
        if self.allow_update: # The first time step is called, this is false
            if self.Active[self.current_particle]:
                # split cats into tracing and seeking
                    # this combines the update_velocity and update_point in the pso_python repos
                if self.cat_mode[self.current_particle] == 0: #tracing
                    # last location, used by the absorbing boundary
                    self.Mlast = 1*self.M[self.current_particle]
                    self.tracing_mode(self.current_particle)
                    self.handle_bounds(self.current_particle)

                    # remove this after debug
                    #self.doneCandidateIteration == True
                else: # seeking
                    #create the candidate pool if it doesnt exist
                    if self.createCandidateSet == True:
                        self.candidateCtr = -1 #incremented to idx 0 in next if statement
                        self.seeking_mode_create_candidates(self.current_particle)
                        self.createCandidateSet = False
                        self.evaluateCandidate = True
                    else:
                        pass # don't create, just iterate in next steps
                    
                    if self.candidateCtr < (len(self.candidate_positions)-1):
                        # iterate through the list of the candidates.
                        # can't call the objective function FROM this class, 
                        # so use a bool to toggle what is being evaluated
                        self.candidateCtr = self.candidateCtr + 1
                        self.doneCandidateIteration = False #redundant, remove in cleanup

                    else:
                        #hit the end of the candidate list. 
                        self.evaluateCandidate = False #for objective func toggle
                        self.seeking_mode_best_position(self.current_particle)
                        self.doneCandidateIteration = True
                        # create a new list next time a particle is in seeking mode
                        self.createCandidateSet = True
                    # seeking cats need no boundary check. the candidates are always feasible

            if self.doneCandidateIteration == True:
                self.current_particle = self.current_particle + 1
            if self.current_particle == self.number_of_particles:
                self.current_particle = 0

            if self.complete() and not suppress_output:
                msg =  "\nPoints: \n" + str(self.Gb) + "\n" + \
                    "Iterations: \n" + str(self.iter) + "\n" + \
                    "Flist: \n" + str(self.F_Gb) + "\n" + \
                    "Norm Flist: \n" + str(np.linalg.norm(self.F_Gb)) + "\n"
                self.debug_message_printout(msg)


    def export_swarm(self):
        #These do NOT export.
        # # These are passed objects created at runtim
        # self.parent # this is an object in memory at runtime
        # self.surrogateOptimizer =  # this is an object in memory at runtime  
        # self.obj_func =  # this is an object in memory at runtime                                             
        # self.constr_func =  # this is an object in memory at runtime    
        # self.useSurrogateModel = # this NEEDS to match every time. Should be part of the init() 
        # self.number_decimals = # this can be changed. IT might be interesting to change between runs
        # self.boundary = boundary     # int. can be chaged, but needs a default
        # These export:


        swarm_export = {            
            # These are values that define the swarm and current solution space
            # These are retained because the dimensionality of M, F_pb, etc. are strict
            'evaluate_threshold': [self.evaluate_threshold],
            'obj_threshold': [self.obj_threshold],
            'targets': [self.targets],
            'lbound': [self.lbound],
            'ubound': [self.ubound],
            'output_size': [self.output_size], # this can be calculated if needed
            'input_size': [self.input_size],  # this can be calculated if needed
            # convergence and step criteria
            'maxit': [self.maxit],                                       
            'E_TOL': [self.E_TOL],                                            
            'iter': [self.iter],
            'current_particle': [self.current_particle],    
            'allow_update': [self.allow_update],
            # optimizer specfic
            'MR': [self.MR],
            'SMP': [self.SMP],
            'SRD': [self.SRD],
            'CDC': [self.CDC],
            'SPC': [self.SPC],
            'cat_mode': [self.cat_mode], 
            'beta': [self.beta],
            'create_candidate_set': [self.createCandidateSet],
            'candidate_ctr': [self.candidateCtr],          
            'candidate_positions': [self.candidate_positions],
            'candidate_probability': [self.candidate_probability],     
            'fitness_values': [self.fitness_values],
            'done_candidate_iter': [self.doneCandidateIteration],    
            'eval_candidate': [self.evaluateCandidate],
            'number_of_particles': [self.number_of_particles], 
            # shared format vars for AntennaCAT set
            'M': [self.M], 
            'Active': [self.Active],                    
            'Gb': [self.Gb],
            'F_Gb': [self.F_Gb],             
            'Pb': [self.Pb],           
            'F_Pb': [self.F_Pb],
            'weights': [self.weights],              
            'Flist': [self.Flist],                                                
            'Fvals': [self.Fvals],                                               
            'Mlast': [self.Mlast]
            } 
        
       
        return swarm_export # this is turned into a dataframe in the driver class

    def import_swarm(self, swarm_export):
        
        # swarm export is a dataframe. this is unpacked and converted just like
        # with the initialized opt_df params

        # These are values that define the swarm and current solution space
        # These are retained because the dimensionality of M, F_pb, etc. are strict
        self.evaluate_threshold = bool(swarm_export['evaluate_threshold'][0]) 
        self.obj_threshold = np.array(swarm_export['obj_threshold'][0]) 
        self.targets = np.array(swarm_export['targets'][0]).reshape(-1, 1)   

        self.lbound = np.array(swarm_export['lbound'][0]) 
        self.ubound = np.array(swarm_export['ubound'][0]) 
        self.output_size = int(swarm_export['output_size'][0])  # this can be calculated if needed
        self.input_size = int(swarm_export['input_size'][0])  # this can be calculated if needed
        # convergence and step criteria
        self.maxit = int(swarm_export['maxit'][0])                                              
        self.E_TOL = float(swarm_export['E_TOL'][0])                                               
        self.iter = int(swarm_export['iter'][0])     # NEED 'RESUME' and 'START OVER' options
        self.current_particle = int(swarm_export['current_particle'][0])         
        self.allow_update = int(swarm_export['allow_update'][0])    # BOOL as INT

        # optimizer specfic
        self.MR = float(swarm_export['MR'][0])   #mixture ratio (MR), % of population in tracing state
        self.SMP = int(swarm_export['SMP'][0]) 
        self.SRD = float(swarm_export['SRD'][0]) 
        self.CDC = int(swarm_export['CDC'][0]) 
        self.SPC = bool(swarm_export['SPC'][0]) 
        self.cat_mode = np.array(swarm_export['cat_mode'][0]) 
        self.beta = float(swarm_export['beta'][0]) 
        self.createCandidateSet = bool(swarm_export['create_candidate_set'][0]) 
        self.candidateCtr = int(swarm_export['candidate_ctr'][0])              
        self.candidate_positions = np.array(swarm_export['candidate_positions'][0]) 
        self.candidate_probability = np.array(swarm_export['candidate_probability'][0])    
        self.fitness_values = np.array(swarm_export['fitness_values'][0]) 
        self.doneCandidateIteration = bool(swarm_export['done_candidate_iter'][0])      
        self.evaluateCandidate = bool(swarm_export['eval_candidate'][0])   
        self.number_of_particles = int(swarm_export['number_of_particles'][0]) 

        # shared format vars for AntennaCAT set

        self.M = np.array(swarm_export['M'][0]) 
        self.Active = np.array(swarm_export['Active'][0])                    
        self.Gb = np.array(swarm_export['Gb'][0]) 
        self.F_Gb = np.array(swarm_export['F_Gb'][0])
        self.Pb = np.array(swarm_export['Pb'][0])              
        self.F_Pb = np.array(swarm_export['F_Pb'][0])  
        self.weights = np.array(swarm_export['weights'][0])                
        self.Flist = np.array(swarm_export['Flist'][0])                                                 
        self.Fvals= np.array(swarm_export['Fvals'][0])                                               
        self.Mlast= np.array(swarm_export['Mlast'][0])    
        

    def get_obj_inputs(self):
        return np.vstack(self.M[self.current_particle])
    
    def get_convergence_data(self):
        best_eval = np.linalg.norm(self.F_Gb)
        iteration = 1*self.iter
        return iteration, best_eval
        
    def get_optimized_soln(self):
        return self.Gb.reshape(-1, 1) #standardization  
    
    def get_optimized_outs(self):
        return self.F_Gb[0] #correction for extra brackets that happen with the math/passing
    
    def absolute_mean_deviation_of_particles(self):
        mean_data = np.array(np.mean(self.M, axis=0)).reshape(1, -1)
        abs_data = np.zeros(np.shape(self.M))
        for i in range(0,self.number_of_particles):
            abs_data[i] = np.squeeze(np.abs(self.M[i]-mean_data))

        abs_mean_dev = np.linalg.norm(np.mean(abs_data,axis=0))
        return abs_mean_dev

    def debug_message_printout(self, msg):
        if self.parent == None:
            print(msg)
        else:
            self.parent.debug_message_printout(msg)