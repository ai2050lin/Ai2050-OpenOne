"""Held sports/weather quotes. No pilot or demonstration quotes."""
bank="""Our team won the basketball final|Heavy rain is falling outside
She scored a goal in soccer|There was thick fog at sunrise
I ran the Boston Marathon|A thunderstorm passed over town
We played doubles tennis|Snow covered the streets this morning
He hit a home run in baseball|The temperature dropped below freezing
I trained for a boxing match|The sun shone all afternoon
Our hockey team won the cup|A blizzard is expected tonight
She won a gold medal in swimming|Strong winds blew across the coast
The goalkeeper stopped a penalty kick|It has been raining since dawn
We practiced volleyball after school|The sky turned cloudy at noon
They won the football championship|Lightning flashed across the sky
The referee called a foul in the game|A cold front arrived yesterday
I entered a cycling race|Hail fell during the storm
She served the winning point in tennis|It was hot and humid all week
He set a record in the high jump|We expect scattered showers tomorrow
I joined a rugby team|A hurricane is approaching the island
He made a three point shot in basketball|The forecast calls for snow
Our soccer team trained on the field|It was sunny and warm yesterday
My sister runs track races|A tornado struck the county
We went to a baseball game|The wind picked up before dawn
I won a badminton tournament|The rain turned to sleet
We watched the Olympic swimming finals|Clear skies are expected on Friday
He scored a touchdown in football|It was bitterly cold this morning
She plays golf every Saturday|We had thunderstorms last night
I entered a local tennis tournament|The storm brought heavy rain
Our club won a rowing race|Thick clouds blocked the sun
I won my first wrestling match|The temperature reached forty degrees
The athlete threw the javelin|Wet snow fell on the hills
I scored two goals in hockey|There is a chance of rain tonight
We raced in a triathlon|A heat wave hit the city
She won the sprint race|A strong breeze blew all day
The pitcher threw a fastball|We woke up to freezing rain
He scored the winning soccer goal|The forecast predicts a thunderstorm
We finished a relay race|The morning mist cleared by noon
My daughter plays competitive tennis|The afternoon was dry and sunny
We won a game of cricket|A snowstorm is on the way
He won a fencing tournament|It was unusually windy yesterday
I competed in the long jump|We saw a rainbow after the rain
Our baseball team made the playoffs|The hurricane brought fierce winds
My coach taught me to dribble a basketball|We had a sudden hailstorm
The crowd cheered for the football team|The clouds cleared this evening
She played in a volleyball league|The forecast says it will be cloudy
I ran a half marathon on Sunday|Rain showers lasted all night
They raced in the cycling championship|Heavy fog rolled in this morning
He played in a soccer match|The first snow fell in December
I won a table tennis match|A warm front is moving north
She trained for a diving competition|Thunder followed a flash of lightning
I kicked a field goal in football|Light rain fell throughout the night
I swam in a championship race|The sky is completely overcast
We played a round of golf|The storm clouds are gathering
Our basketball team scored ninety points|The temperature will rise tomorrow
She set a new record in the hurdles|A freezing wind swept the valley
The striker kicked the soccer ball|We had sunshine all weekend
We watched a professional boxing match|It snowed all evening
She won the gymnastics competition|The morning was wet and windy
He ran in the Olympic relay|The rain stopped at midday
The tennis player hit a backhand|Gusty winds are forecast for Monday
We practiced shooting basketball hoops|A severe storm struck last night
We played a friendly game of rugby|It rained heavily this afternoon
I trained for a bicycle race|The days have been hot and dry
He played baseball in the stadium|A thundercloud drifted overhead
She won a skiing competition|We had a week of dense fog
I watched the hockey playoffs|A sudden downpour soaked the streets
Our team won the handball match|The wind blew snow across the road""".splitlines()
assert len(bank)==64 and len(set(w for pair in bank for w in pair.split('|')))==128
