// Every vehicle in the garage, in strip order. To add one: put its entry here and its files beside the page.
// kind is 'car' or 'bike'; stage is the backdrop colour and ink the text on it ('light' or 'dark').
// file is the web model; fbx and blend are ZIP archives for download.
// A paint is [label, swatch, body colour, roof colour, plate colour]; roof and plate are optional.
export const VEHICLES = {
  ambassador: {
    kind: 'car', name: 'Ambassador', full: 'Hindustan Ambassador', hindi: 'एम्बेसडर', years: '1958 – 2014', stage: '#2f7357', ink: 'light',
    file: 'ambassador.glb', prefix: '',
    fbx: './files/ambassador-fbx.zip', blend: './files/ambassador-blend.zip',
    tagline: 'The saloon that carried ministers, families and half the taxis of Kolkata.',
    halfLength: 2.45,
    paints: [
      ['Ivory white', '#ebe7dc', '#d8d2c2'],
      ['Kolkata taxi yellow', '#f1b80a', '#e7a600'],
      ['Classic black', '#18191b', '#08090a'],
      ['Heritage maroon', '#6e1f27', '#55101a'],
      ['Pastel blue', '#9db8ca', '#86a5ba'],
    ],
  },
  padmini: {
    kind: 'car', name: 'Padmini', full: 'Premier Padmini', hindi: 'पद्मिनी', years: '1964 – 2001', stage: '#ee8f78', ink: 'dark',
    file: 'padmini.glb', prefix: 'padmini-',
    fbx: './files/padmini-fbx.zip', blend: './files/padmini-blend.zip',
    tagline: 'Bombay’s black-and-yellow taxi, the Indian-built Fiat 1100.',
    halfLength: 2.12,
    paints: [
      ['Kaali-peeli taxi', 'linear-gradient(#f2c200 0 42%, #151617 42%)', '#0c0d0e', '#f0b800', '#f2c200'],
      ['Premier white', '#ece8dc', '#dcd6c6', null, '#eeede6'],
      ['Sky blue', '#a9c8da', '#93b6cb', null, '#eeede6'],
      ['Fiat red', '#a3242a', '#8a151c', null, '#eeede6'],
      ['Midnight blue', '#243650', '#16243a', null, '#eeede6'],
    ],
  },
  maruti: {
    kind: 'car', name: 'Maruti 800', full: 'Maruti 800', hindi: 'मारुति', years: '1983 – 2014', stage: '#f2b92c', ink: 'dark',
    file: 'maruti.glb', prefix: 'maruti-',
    fbx: './files/maruti-fbx.zip', blend: './files/maruti-blend.zip',
    tagline: 'The small hatchback that put India on wheels.',
    halfLength: 1.68,
    paints: [
      ['Superior white', '#efeee9', '#e4e2db', null, '#eeede6'],
      ['Silky silver', '#b8bbbd', '#a9adb0', null, '#eeede6'],
      ['Bright red', '#b3191e', '#97121a', null, '#eeede6'],
      ['Pearl blue', '#4f6f9a', '#3c5c88', null, '#eeede6'],
      ['Black', '#1b1c1e', '#111214', null, '#eeede6'],
    ],
  },
  nano: {
    kind: 'car', name: 'Nano', full: 'Tata Nano', hindi: 'नैनो', years: '2008 – 2018', stage: '#14858c', ink: 'light',
    file: 'nano.glb', prefix: 'nano-',
    fbx: './files/nano-fbx.zip', blend: './files/nano-blend.zip',
    tagline: 'The original one-lakh car, with its engine in the back.',
    halfLength: 2.25,
    paints: [
      ['Sunshine yellow', '#f0b010', '#eca400', null, '#eeede6'],
      ['Ivory white', '#efeee9', '#e4e2db', null, '#eeede6'],
      ['Lunar silver', '#b8bbbd', '#a9adb0', null, '#eeede6'],
      ['Summer blue', '#a9c8dc', '#93b9d2', null, '#eeede6'],
      ['Racing red', '#b3191e', '#97121a', null, '#eeede6'],
    ],
  },
}
