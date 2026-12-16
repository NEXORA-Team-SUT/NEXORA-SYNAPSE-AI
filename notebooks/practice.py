import numpy as np 


# x = np.array([3.17, 4.00, 3.24, 3.31, 3.82])

# print(x.shape)

# print(f"Mean = {round(x.mean(), 2)}")

# print(f"Stander divison = {round(x.std(), 2)}")

# print(f"Max value : {x.max()}")

# print(f"Min value: {x.min()}")

# print(f"Index Max Value in Data: {x.argmax()}")

# print(f"index Min value in Data: {x.argmin()}")

# Z = (x-x.mean()) / x.std()
# print(f"Z-Score:{Z.round(2)}")

# print(np.sort(x))

# print(np.percentile(x, 50))

# print(np.where(x > 3.5 ))


# print("m "* 20)






# # m = np.array([[3.17, 1.0] ,
# #             [4.00, 2.0] , 
# #             [3.24, 3.0]])

# # print(f"total column and Rows: {m.shape}")

# # print(f"Mean for axis 1: {(m.mean(axis=0))}")
# # print(f"Mean for axis 2:{(m.mean(axis=1))} ")


# # print(f"First Row: {(m[0])}")
# # print(f"Second row:{(m[1])}")
# # print(f"third row: {m[2]}")

# # print(f"First coulmn:{m[:, 0]}")

# # print(f"Seconde Coulmn: {m[:, 1]}")


# energy = np.array([
#     100, 105, 98, 102, 103,
#     99, 101, 100, 180, 97
# ])

# mean = energy.mean()
# std = energy.std()

# print(mean)

# z = (energy - mean ) / std 

# outliers = energy[z > 2]

# print (outliers)


# actual = np.array([100, 120, 150, 130, 160, 140])

# pred = np.array([110, 115, 140, 125, 150, 135])

# error = actual - pred 
# abslute_error = abs(error)
# mae = np.mean(abslute_error)>
# rmse = np.sqrt(np.mean(error ** 2))
# print(f"Error:{error}")
# print(f"Abslute error: {abslute_error}")

# print(f"MAE: {mae}")
# print(f"RMSE: {round(rmse, 2)}")

# x = np.array(
# [    [10, 11, 12],
#     [13, 14, 15] ,
#     [16, 17, 18],
#     [19, 20, 21]]
#     )

# # print(x.ndim)
# # print(x.shape)
# # print(x.size)
# print(x[0:2, 0:2 ])

# ma = np.array([100, 102, 98, 101, 99])

# mb = np.array([100, 100, 100, 100, 150])

# mean_a = ma.mean()
# mean_b = mb.mean()

# std_a = ma.std()
# std_b = mb.std()


# print(f"Mean Machen A:{round((mean_a),2)}")
# print(f"Mean Machen B:{round((mean_b),2)}")

# print(f"Stander divison Machen A:{round((std_a), 2)}")
# print(f"Stander divison Machen B:{round((std_b), 2)}")

# kwh_a = 100 
# prodeuct_a = 100 

# kwh_b = 150 
# prodeuct_b = 120 

# energy_efficiency_a = kwh_a / prodeuct_a

# energy_efficiency_b = kwh_b / prodeuct_b


# print(f"Energy efficiency Machen A: {energy_efficiency_a}")

# print(f"Energy efficiency Machen B: {energy_efficiency_b}")

# energy_per_unit = np.array([
#     1.00, 1.02, 1.01, 1.03, 1.25,
#     1.01, 1.02, 1.00, 1.01, 1.02
# ])

# mean_per_unit = np.mean(energy_per_unit)

# median_per_unit = np.median(energy_per_unit)

# print(f"Mean per Unit: {round(mean_per_unit, 2)}")

# print(f"Median Per Unit: {round(median_per_unit, 2)}")

# data = np.array([10, 10, 10, 10, 20])

# print(data.mean())
# print(data.var())
# print(data.std())

# energy = np.array([
#     100, 102, 98, 101, 99,
#     105, 103, 110, 115, 150
# ])

# p90 = np.percentile(energy, 90)

# print(round(p90, 2))

# energy = np.array([10, 12, 16, 14, 15, 15])

# p25 = np.percentile(energy, 25)
# p50 = np.percentile(energy, 50)
# p75 = np.percentile(energy, 75)

# print("P25:", p25)
# print("P50:", p50)
# print("P75:", p75)
# print("IQR:", p75 - p25 )



# IQR  = P25 - p75  
#  Lower Bound = P25 - 1.5 x IQR
# upper Bound = P75 + 1.5 x IQR


# energy = np.array([10, 12, 14, 15, 15, 16, 25])

# mean_energy = np.mean(energy)
# std_energy = np.std(energy)
# max_energy = np.max(energy)
# min_energy = np.min(energy)
# median_energy = np.median(energy)
# p25 = np.percentile(energy, 25)
# p75 = np.percentile(energy, 75)
# iqr_energy = p75 - p25 

# lower_bound = p25 - 1.5 * iqr_energy
# upper_bound = p75 + 1.5 * iqr_energy

# outliers = energy[
#     (energy < lower_bound) |
#     (energy > upper_bound)
# ]

# print(f""""
#     Max Energy : {max_energy}
#     Mean: {round(mean_energy, 2)}
#     Median : {median_energy}
#     STD :{round(std_energy, 2)}
#     IQR : {iqr_energy}
#     Boundres : ({lower_bound} - {upper_bound} )
#     Outliers : {outliers}
# """)

# energy = np.array([100, 120, 150, 130])
# productes = np.array([100, 120, 150, 100])

# energy_mean = np.mean(energy)
# energy_std = np.std(energy)

# p25_energy  = np.percentile(energy, 25)
# p75_energy  = np.percentile(energy, 75)
# iqr_energy = p75_energy - p25_energy 

# lower_bounder_energy = p25_energy - 1.5 * iqr_energy
# upper_bounder_energy  = p75_energy + 1.5 * iqr_energy

# outlire_energy = energy[
#     (energy  < lower_bounder_energy ) |
#     (energy > upper_bounder_energy )
# ]

# productes_mean = np.mean(productes)
# productes_std = np.std(productes)

# p25_product = np.percentile(productes, 25)
# p75_product = np.percentile(productes, 75)
# iqr_product = p75_product - p25_product

# lower_bounder_product = p25_product - 1.5 * iqr_product
# upper_bounder_product = p75_product + 1.5 * iqr_product

# outlire_product = productes[
#     (productes < lower_bounder_product ) | 
#     (productes > upper_bounder_product  )
# ]

# energy_per_unit = energy / productes
# high_consumption = energy_per_unit[np.where(energy_per_unit > 1.20 )]

# print(f"""

#     Energy mean : {energy_mean}
#     Stander devision Energy : {energy_std}
#     Bounders Energy  : ({lower_bounder_energy} : {upper_bounder_energy}) 
#     outliers Energy : {outlire_energy}
#     {"-" *50 }
#     Product Mean : {productes_mean}
#     Stander devision Product: {productes_std}
#     Bounders productes : ({lower_bounder_product} : {upper_bounder_product})
#     outliers Products ; {outlire_product}
#     {"-" *50}
#     Energy per Unite mean : {energy_per_unit.mean()}
#     Energy Production : {energy_per_unit}
#     High consumption : {high_consumption}
# """)

# temperature = np.array([60, 65, 70, 95, 75, 105, 80])

# position_high_consumption = np.where(temperature > 90 )

# high_consumption = temperature[position_high_consumption]


# print(position_high_consumption)
# print(f"High consmptin :{high_consumption}")


# energy = np.array([100, 110, 130, 95, 150, 105, 140])
# machine_ids = np.array(["M1", "M2", "M3", "M4", "M5", "M6", "M7"])

# position_high_energy = np.where(energy > 120 )
# high_consumption = energy[position_high_energy]
# high_machen = machine_ids[position_high_energy]
# print("position:", position_high_energy)
# print("high Consumption:", high_consumption)

# print(high_machen)


# energy = np.array([100, 150, 130, 90])
# temperature = np.array([60, 95, 70, 65])
# machine_ids = np.array(["M1", "M2", "M3", "M4"])

# position_high_temp_ener = np.where(~(energy > 120) & ~(temperature > 90 ))
# high_machines = machine_ids[position_high_temp_ener]

# status = np.where((energy > 120) | (temperature > 90), "Warning", "Normal")

# for machine, state in zip(machine_ids, status):
#     print(f"{machine} : {state}")

# energy = np.array([100, 150, 130, 90, 160])

# machine_ids = np.array(["M1", "M2", "M3", "M4", "M5"])

# status = np.where(energy > 120, "Warning", "Normal")

# for machine, state in zip(machine_ids, status):
#     print(f"{machine}: {state}")



# machine_status = np.array([
#     "Normal", "Warning", "Normal",
#     "Fault", "Warning", "Normal",
#     "Fault", "Normal"
# ])

# status,counts = np.unique(machine_status, return_counts=True )

# percentage = (counts / len(machine_status)) * 100 

# print(status)
# print(counts)
# print(percentage)

# energy = np.array([100, 110, 120, 130,
#                    140, 150, 160, 170,
#                    180, 190, 200, 210])

# energy_matrix = energy.reshape(3, 4)

# print(energy_matrix)

# temperature = np.array([
#     60, 65, 70,
#     75, 80, 85,
#     90, 95, 100,
#     105, 110, 115
# ])

# temperature_matrix = temperature.reshape(4, 3)

# print(temperature_matrix)

energy = np.array([
    100, 110, 120, 130,
    140, 150, 160, 170,
    180, 190, 200, 210
])

energy_matrix = energy.reshape(3, 4)
# mean_per_day1= np.mean(energy_matrix, axis=0)
# mean_per_day2= np.mean(energy_matrix, axis=1)
# mean_per_day3= np.mean(energy_matrix, axis=2)
# print(energy_matrix)
# print(mean_per_day1)
# print(mean_per_day2)
# print(mean_per_day3)
print(energy_matrix[:,2])