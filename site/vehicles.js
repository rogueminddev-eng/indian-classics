// Every vehicle in the garage, in strip order. To add one: put its entry here and its files beside the page.
// kind is 'car' or 'bike'; stage is the backdrop colour and ink the text on it ('light' or 'dark').
// file is the web model; fbx and blend are ZIP archives for download.
// slide is how far sliding rear doors run: [metres back, metres out]. Bikes steer instead of opening doors.
// A paint is [label, swatch, body colour, roof colour, plate colour]; roof and plate are optional.
export const VEHICLES = {
  ambassador: {
    kind: 'car', name: 'Ambassador', full: 'Hindustan Ambassador', years: '1958 – 2014', stage: '#2f7357', ink: 'light',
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
    kind: 'car', name: 'Padmini', full: 'Premier Padmini', years: '1964 – 2001', stage: '#ee8f78', ink: 'dark',
    file: 'padmini.glb', prefix: 'padmini-',
    fbx: './files/padmini-fbx.zip', blend: './files/padmini-blend.zip',
    tagline: 'Bombay’s black-and-yellow taxi, the Indian-built Fiat 1100.',
    halfLength: 2.12,
    paints: [
      ['Bombay taxi', 'linear-gradient(#f2c200 0 42%, #151617 42%)', '#0c0d0e', '#f0b800', '#f2c200'],
      ['Premier white', '#ece8dc', '#dcd6c6', null, '#eeede6'],
      ['Sky blue', '#a9c8da', '#93b6cb', null, '#eeede6'],
      ['Fiat red', '#a3242a', '#8a151c', null, '#eeede6'],
      ['Midnight blue', '#243650', '#16243a', null, '#eeede6'],
    ],
  },
  maruti: {
    kind: 'car', name: 'Maruti 800', full: 'Maruti 800', years: '1983 – 2014', stage: '#f2b92c', ink: 'dark',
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
    kind: 'car', name: 'Nano', full: 'Tata Nano', years: '2008 – 2018', stage: '#14858c', ink: 'light',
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
  omni: {
    kind: 'car', name: 'Omni', full: 'Maruti Omni', years: '1984 – 2019', stage: '#5b6f9e', ink: 'light',
    file: 'omni.glb', prefix: 'omni-', slide: [.78, .052],
    fbx: './files/omni-fbx.zip', blend: './files/omni-blend.zip',
    tagline: 'The sliding-door van that was school bus, ambulance and shop on wheels.',
    halfLength: 2.1,
    paints: [
      ['Superior white', '#efeee9', '#e4e2db', '#e4e2db', '#eeede6'],
      ['Silky silver', '#b8bbbd', '#a9adb0', '#a9adb0', '#eeede6'],
      ['Bright red', '#b3191e', '#97121a', '#97121a', '#eeede6'],
      ['Pearl blue', '#4f6f9a', '#3c5c88', '#3c5c88', '#eeede6'],
      ['Forest green', '#24503f', '#173c2e', '#173c2e', '#eeede6'],
    ],
  },
  bullet: {
    kind: 'bike', name: 'Bullet 350', full: 'Royal Enfield Bullet', years: '1955 – 2010', stage: '#b8432f', ink: 'light',
    file: 'bullet.glb', prefix: 'bullet-',
    fbx: './files/bullet-fbx.zip', blend: './files/bullet-blend.zip',
    tagline: 'The thumping cast-iron single, built in Madras for over fifty years.',
    halfLength: 1.32,
    paints: [
      ['Classic black', '#17181a', '#050506', null, '#eeede6'],
      ['Bullet red', '#a01a1c', '#84080c', null, '#eeede6'],
      ['Army green', '#4c5138', '#363b24', null, '#eeede6'],
      ['Royal blue', '#1f3d73', '#122c5c', null, '#eeede6'],
      ['Silver grey', '#a9adb0', '#9b9fa3', null, '#eeede6'],
    ],
  },
  classic: {
    kind: 'bike', name: 'Classic 350', full: 'Royal Enfield Classic', years: '2009 – 2020', stage: '#7d6a4f', ink: 'light',
    file: 'classic.glb', prefix: 'classic-',
    fbx: './files/classic-fbx.zip', blend: './files/classic-blend.zip',
    tagline: 'The post-war look, reborn with a sprung saddle and discs at both ends.',
    halfLength: 1.32,
    paints: [
      ['Classic maroon', '#7a1320', '#5c0711', null, '#eeede6'],
      ['Classic black', '#17181a', '#050506', null, '#eeede6'],
      ['Lagoon blue', '#1b7f86', '#0d6a72', null, '#eeede6'],
      ['Ash grey', '#8d9091', '#7d8183', null, '#eeede6'],
      ['Desert sand', '#b89f74', '#a68b5e', null, '#eeede6'],
    ],
  },
  himalayan: {
    kind: 'bike', name: 'Himalayan 450', full: 'Royal Enfield Himalayan', years: '2023 onwards', stage: '#6b7580', ink: 'light',
    file: 'himalayan.glb', prefix: 'himalayan-',
    fbx: './files/himalayan-fbx.zip', blend: './files/himalayan-blend.zip',
    tagline: 'The mountain tourer, with long-travel suspension and a 21-inch front wheel.',
    halfLength: 1.36,
    paints: [
      ['Black and gold', '#17181a', '#050506', null, '#eeede6'],
      ['Snow white', '#dcdcd6', '#d2d2ca', null, '#eeede6'],
      ['Mountain brown', '#8a6f52', '#6e5236', null, '#eeede6'],
      ['Slate grey', '#5d656b', '#444c52', null, '#eeede6'],
      ['Poppy blue', '#2c6fa8', '#17568f', null, '#eeede6'],
    ],
  },
}
