Generate a clean CSV table of marine ship spare parts for a procurement catalogue.
Output ONLY raw CSV text (no markdown fences, no commentary).
Use these exact column headers:
part_number,part_name,category,manufacturer,unit_price_usd,lead_time_days,min_order_qty,compatibility

Include 12 rows covering marine diesel engine spares, auxiliary pump seals, fuel injectors, turbocharger bearings, bilge valves, and heat exchanger gaskets across three suppliers: NordSea Marine Supply, Kelvin-Vane Propulsion, and HarborWorks Valve & Seal.
Use realistic part numbers (e.g. NSM-4012, KVP-8820, HWV-2105), integer lead_time_days, integer min_order_qty, and numeric unit_price_usd.
Keep all values plain ASCII without commas inside fields.
